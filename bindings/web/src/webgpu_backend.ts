/**
 * WebGPU compute backend for Mikiri v1.
 *
 * Uploads BF16 matrix weights packed as `u32` (2x uint16 per word) and FP32
 * embeddings/norms/biases directly into GPU storage buffers, keeps per-seat
 * `RingHistory` KV state resident on GPU, and dispatches `wgsl/mikiri_v1.wgsl`.
 */

import {
  type OutcomeManifest,
  type MikiriManifest,
  type ParsedMikiriPackage,
  type TensorRecord,
  packBf16AsU32,
} from "./safetensors.ts";

// Minimal structural WebGPU types so this module typechecks cleanly with or without @webgpu/types.
export interface GpuAdapterLike {
  requestDevice(desc?: Record<string, unknown>): Promise<GpuDeviceLike>;
}
export interface GpuDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: { layout: "auto"; compute: { module: unknown; entryPoint: string } }): GpuPipelineLike;
  createBuffer(desc: { size: number; usage: number; mappedAtCreation?: boolean }): GpuBufferLike;
  createBindGroup(desc: { layout: unknown; entries: Array<{ binding: number; resource: { buffer: GpuBufferLike } }> }): unknown;
  createCommandEncoder(): GpuCommandEncoderLike;
  queue: {
    writeBuffer(buffer: GpuBufferLike, offset: number, data: BufferSource): void;
    submit(commands: unknown[]): void;
  };
  destroy(): void;
}
export interface GpuPipelineLike {
  getBindGroupLayout(index: number): unknown;
}
export interface GpuBufferLike {
  size: number;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
export interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassLike;
  copyBufferToBuffer(src: GpuBufferLike, srcOff: number, dst: GpuBufferLike, dstOff: number, size: number): void;
  finish(): unknown;
}
export interface GpuComputePassLike {
  setPipeline(pipeline: GpuPipelineLike): void;
  setBindGroup(index: number, bg: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

const GPU_USAGE_MAP_READ = 0x0001;
const GPU_USAGE_COPY_SRC = 0x0004;
const GPU_USAGE_COPY_DST = 0x0008;
const GPU_USAGE_UNIFORM = 0x0040;
const GPU_USAGE_STORAGE = 0x0080;
const GPU_MAP_READ = 0x0001;

export function softmaxInplace(arr: Float32Array, offset: number, len: number): void {
  let maxV = -Infinity;
  for (let i = 0; i < len; i++) {
    if (arr[offset + i] > maxV) maxV = arr[offset + i];
  }
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(arr[offset + i] - maxV);
    arr[offset + i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let i = 0; i < len; i++) arr[offset + i] *= inv;
}

export function normalizeState(o: OutcomeManifest, value: Float32Array, temperature: Float32Array): void {
  for (let i = 0; i < temperature.length; i++) {
    softmaxInplace(value, i * o.value_bins, o.value_bins);
    temperature[i] = o.temperature_unit * Math.exp(temperature[i]);
  }
}

export interface ForwardOutput {
  frames: number;
  logits: Float32Array;
  probabilities: Float32Array;
  outcomeActionProbs: Float32Array | undefined;
  outcomeTileDanger: Float32Array | undefined;
  outcomeValueProbs: Float32Array | undefined;
  outcomeTemperature: Float32Array | undefined;
}

export interface MikiriComputeRing {
  position: number;
  validLength: number;
  reset(): void;
  clone(): MikiriComputeRing;
  destroy(): void;
}

export const logAlpha = Math.log(Math.fround(0.003));

export interface MikiriComputeBackend {
  readonly kind: "webgpu" | "wasm" | "reference";
  readonly manifest: MikiriManifest;
  createRing(): MikiriComputeRing;
  advance(
    ring: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
  ): Promise<ForwardOutput>;
  probe(
    parentRing: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
  ): Promise<ForwardOutput>;
  destroy(): void;
}

export class WebGpuRing implements MikiriComputeRing {
  public position = 0;
  public validLength = 0;
  public readonly kvBuffer: GpuBufferLike;
  private readonly device: GpuDeviceLike;
  private readonly byteSize: number;

  constructor(device: GpuDeviceLike, byteSize: number) {
    this.device = device;
    this.byteSize = byteSize;
    this.kvBuffer = device.createBuffer({
      size: Math.max(byteSize, 16),
      usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC | GPU_USAGE_COPY_DST,
    });
  }

  public reset(): void {
    this.position = 0;
    this.validLength = 0;
  }

  public clone(): WebGpuRing {
    const copy = new WebGpuRing(this.device, this.byteSize);
    copy.position = this.position;
    copy.validLength = this.validLength;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.kvBuffer, 0, copy.kvBuffer, 0, this.byteSize);
    this.device.queue.submit([enc.finish()]);
    return copy;
  }

  public destroy(): void {
    this.kvBuffer.destroy();
  }
}

export const REQUIRED_WGSL_ENTRY_POINTS = [
  "embed_and_rotate",
  "rmsnorm",
  "gemm_bf16",
  "gemm_f32",
  "temporal_qk_norm_rope_write",
  "temporal_gqa_attend",
  "temporal_ring_commit",
  "spatial_qk_norm",
  "spatial_mha_attend",
  "relu2_inplace",
  "swiglu_act",
  "residual_add",
  "readout_mask_softmax",
  "outcome_tile_danger_softmax",
  "extract_key_rows",
  "outcome_action_softmax",
  "outcome_q_prep",
] as const;

export class WebGpuMikiriBackend implements MikiriComputeBackend {
  public readonly kind = "webgpu" as const;
  public readonly manifest: MikiriManifest;

  private readonly device: GpuDeviceLike;
  private readonly pipelines = new Map<string, GpuPipelineLike>();
  private readonly weightBuffers = new Map<string, GpuBufferLike>();
  private readonly zeroBiasBuffer: GpuBufferLike;
  private readonly redRowsBuffer: GpuBufferLike;
  private readonly kvRingBytes: number;
  private readonly isBf16: boolean;

  private constructor(device: GpuDeviceLike, pkg: ParsedMikiriPackage, wgslSource: string) {
    this.device = device;
    this.manifest = pkg.manifest;
    this.isBf16 = pkg.manifest.matrix_dtype === "bf16";

    const a = pkg.manifest.actor;
    const ringCap = Math.max(1, a.window - 1);
    this.kvRingBytes = a.layers * 2 * a.keys * a.temporal_kv_heads * ringCap * a.temporal_head_dim * 4;

    const module = device.createShaderModule({ code: wgslSource });
    for (const ep of REQUIRED_WGSL_ENTRY_POINTS) {
      this.pipelines.set(
        ep,
        device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: ep } }),
      );
    }

    for (const [name, rec] of pkg.tensors.entries()) {
      this.weightBuffers.set(name, this.uploadTensor(rec));
    }
    this.zeroBiasBuffer = this.createAndWrite(new Float32Array(4), GPU_USAGE_STORAGE);
    const redRows = new Uint32Array(
      pkg.manifest.riichi.red_tile_rows.length > 0 ? pkg.manifest.riichi.red_tile_rows : [0],
    );
    this.redRowsBuffer = this.createAndWrite(redRows, GPU_USAGE_STORAGE);
  }

  public static async isSupported(): Promise<boolean> {
    const nav = globalThis.navigator as { gpu?: { requestAdapter(): Promise<GpuAdapterLike | null> } } | undefined;
    if (!nav?.gpu) return false;
    try {
      const adapter = await nav.gpu.requestAdapter();
      return adapter !== null;
    } catch {
      return false;
    }
  }

  public static async create(pkg: ParsedMikiriPackage, wgslSource: string): Promise<WebGpuMikiriBackend> {
    const nav = globalThis.navigator as { gpu?: { requestAdapter(): Promise<GpuAdapterLike | null> } } | undefined;
    if (!nav?.gpu) {
      throw new Error("mikiri: WebGPU is not available in this environment");
    }
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      throw new Error("mikiri: failed to acquire WebGPU adapter");
    }
    const device = await adapter.requestDevice();
    return new WebGpuMikiriBackend(device, pkg, wgslSource);
  }

  private uploadTensor(rec: TensorRecord): GpuBufferLike {
    if (rec.dtype === "BF16") {
      const packed = packBf16AsU32(rec.bytes);
      return this.createAndWrite(packed, GPU_USAGE_STORAGE);
    }
    const aligned = new Uint8Array(Math.max(4, Math.ceil(rec.byteLength / 4) * 4));
    aligned.set(rec.bytes);
    return this.createAndWrite(aligned, GPU_USAGE_STORAGE);
  }

  private createAndWrite(data: ArrayBufferView, usage: number): GpuBufferLike {
    const alignedSize = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
    const buf = this.device.createBuffer({ size: alignedSize, usage: usage | GPU_USAGE_COPY_DST });
    this.device.queue.writeBuffer(buf, 0, data as BufferSource);
    return buf;
  }

  private allocStorage(byteLength: number): GpuBufferLike {
    const size = Math.max(16, Math.ceil(byteLength / 16) * 16);
    return this.device.createBuffer({ size, usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC | GPU_USAGE_COPY_DST });
  }

  private makeUniformU32(values: number[]): GpuBufferLike {
    return this.createAndWrite(new Uint32Array(values), GPU_USAGE_UNIFORM);
  }

  private makeUniformMixed(fn: (dv: DataView) => void, bytes: number): GpuBufferLike {
    const buf = new ArrayBuffer(Math.max(16, Math.ceil(bytes / 16) * 16));
    fn(new DataView(buf));
    return this.createAndWrite(new Uint8Array(buf), GPU_USAGE_UNIFORM);
  }

  public createRing(): WebGpuRing {
    return new WebGpuRing(this.device, this.kvRingBytes);
  }

  private dispatchGemm(
    enc: GpuCommandEncoderLike,
    ephemeral: GpuBufferLike[],
    aBuf: GpuBufferLike,
    wName: string,
    biasName: string | null,
    cBuf: GpuBufferLike,
    m: number,
    n: number,
    k: number,
  ): void {
    const pipeline = this.pipelines.get(this.isBf16 ? "gemm_bf16" : "gemm_f32")!;
    const uBuf = this.makeUniformU32([m, n, k, biasName ? 1 : 0]);
    ephemeral.push(uBuf);
    const wBuf = this.weightBuffers.get(wName)!;
    const bBuf = biasName ? this.weightBuffers.get(biasName)! : this.zeroBiasBuffer;
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: aBuf } },
        { binding: this.isBf16 ? 2 : 5, resource: { buffer: wBuf } },
        { binding: 3, resource: { buffer: bBuf } },
        { binding: 4, resource: { buffer: cBuf } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(n / 16), Math.ceil(m / 16), 1);
    pass.end();
  }

  private dispatchRmsNorm(
    enc: GpuCommandEncoderLike,
    ephemeral: GpuBufferLike[],
    inBuf: GpuBufferLike,
    weightName: string | null,
    outBuf: GpuBufferLike,
    rows: number,
    dim: number,
    eps: number,
  ): void {
    const pipeline = this.pipelines.get("rmsnorm")!;
    const uBuf = this.makeUniformMixed((dv) => {
      dv.setUint32(0, rows, true);
      dv.setUint32(4, dim, true);
      dv.setUint32(8, weightName ? 1 : 0, true);
      dv.setFloat32(12, eps, true);
    }, 16);
    ephemeral.push(uBuf);
    const wBuf = weightName ? this.weightBuffers.get(weightName)! : this.zeroBiasBuffer;
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: inBuf } },
        { binding: 2, resource: { buffer: wBuf } },
        { binding: 3, resource: { buffer: outBuf } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(rows, 1, 1);
    pass.end();
  }

  private dispatchResidual(
    enc: GpuCommandEncoderLike,
    ephemeral: GpuBufferLike[],
    xBuf: GpuBufferLike,
    yBuf: GpuBufferLike,
    count: number,
  ): void {
    const pipeline = this.pipelines.get("residual_add")!;
    const uBuf = this.makeUniformU32([count, 0, 0, 0]);
    ephemeral.push(uBuf);
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: yBuf } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(count / 64), 1, 1);
    pass.end();
  }

  private dispatchSliceRows(
    enc: GpuCommandEncoderLike,
    ephemeral: GpuBufferLike[],
    inBuf: GpuBufferLike,
    outBuf: GpuBufferLike,
    frames: number,
    srcKeys: number,
    startKey: number,
    outKeys: number,
    width: number,
  ): void {
    const pipeline = this.pipelines.get("extract_key_rows")!;
    const uBuf = this.makeUniformU32([frames, srcKeys, startKey, outKeys, width, 0, 0, 0]);
    ephemeral.push(uBuf);
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: inBuf } },
        { binding: 2, resource: { buffer: outBuf } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil((frames * outKeys * width) / 64), 1, 1);
    pass.end();
  }

  private async runCore(
    ring: WebGpuRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    writeRing: boolean,
    withOutcome: boolean,
  ): Promise<ForwardOutput> {
    const a = this.manifest.actor;
    if (withOutcome && !this.manifest.outcome) {
      throw new Error("mikiri: model does not include an outcome decoder");
    }
    if (frames <= 0) {
      throw new Error("mikiri: frames must be positive");
    }
    const rows = frames * a.keys;
    const tq = a.temporal_heads * a.temporal_head_dim;
    const tkv = a.temporal_kv_heads * a.temporal_head_dim;
    const sd = a.spatial_heads * a.spatial_head_dim;
    const ringCap = Math.max(1, a.window - 1);
    const ephemeral: GpuBufferLike[] = [];

    // Convert Int16 cells and Uint8 masks to 32-bit storage arrays for WGSL.
    const cellsI32 = new Int32Array(cells.length);
    for (let i = 0; i < cells.length; i++) cellsI32[i] = cells[i];
    const maskU32 = new Uint32Array(legalMasks.length);
    for (let i = 0; i < legalMasks.length; i++) maskU32[i] = legalMasks[i] ? 1 : 0;

    const cellsBuf = this.createAndWrite(cellsI32, GPU_USAGE_STORAGE);
    const maskBuf = this.createAndWrite(maskU32, GPU_USAGE_STORAGE);
    const xBuf = this.allocStorage(rows * a.width * 4);
    const normBuf = this.allocStorage(rows * a.width * 4);
    const tQkvBuf = this.allocStorage(rows * (tq + 2 * tkv) * 4);
    const tQBuf = this.allocStorage(rows * tq * 4);
    const tAttnBuf = this.allocStorage(rows * tq * 4);
    const projBuf = this.allocStorage(rows * a.width * 4);
    const sQBuf = this.allocStorage(rows * sd * 4);
    const sAttnBuf = this.allocStorage(rows * sd * 4);
    const ffnBuf = this.allocStorage(rows * a.ffn_width * 4);
    const tileRowsBuf = this.allocStorage(frames * a.tile_keys * a.width * 4);
    const regRowsBuf = this.allocStorage(frames * a.width * 4);
    const tileLogitsBuf = this.allocStorage(frames * a.tile_keys * a.tile_families * 4);
    const globalLogitsBuf = this.allocStorage(frames * a.global_actions * 4);
    const logitsBuf = this.allocStorage(frames * a.actions * 4);
    const probsBuf = this.allocStorage(frames * a.actions * 4);

    // Per-layer temporal & spatial KV taps (kept intact for atomic post-pass commit & optional outcome cross-attention).
    const tapTK: GpuBufferLike[] = [];
    const tapTV: GpuBufferLike[] = [];
    const tapSK: GpuBufferLike[] = [];
    const tapSQkv: GpuBufferLike[] = [];
    for (let i = 0; i < a.layers; i++) {
      const kBuf = this.allocStorage(rows * tkv * 4);
      const vBuf = this.allocStorage(rows * tkv * 4);
      tapTK.push(kBuf);
      tapTV.push(vBuf);
      ephemeral.push(kBuf, vBuf);
      if (withOutcome || i === 0) {
        const skBuf = this.allocStorage(rows * sd * 4);
        const sqkvBuf = this.allocStorage(rows * 3 * sd * 4);
        tapSK.push(skBuf);
        tapSQkv.push(sqkvBuf);
        ephemeral.push(skBuf, sqkvBuf);
      }
    }

    ephemeral.push(
      cellsBuf, maskBuf, xBuf, normBuf, tQkvBuf, tQBuf,
      tAttnBuf, projBuf, sQBuf, sAttnBuf, ffnBuf,
      tileRowsBuf, regRowsBuf, tileLogitsBuf, globalLogitsBuf, logitsBuf, probsBuf,
    );

    const enc = this.device.createCommandEncoder();

    // 1. Embed + alpha rotation.
    {
      const p = this.pipelines.get("embed_and_rotate")!;
      const uBuf = this.makeUniformMixed((dv) => {
        dv.setUint32(0, frames, true);
        dv.setUint32(4, a.keys, true);
        dv.setUint32(8, a.slots, true);
        dv.setUint32(12, a.width, true);
        dv.setUint32(16, a.cell_vocab, true);
        dv.setFloat32(20, logAlpha, true);
        dv.setFloat32(24, a.rope_base, true);
        dv.setUint32(28, 0, true);
      }, 32);
      ephemeral.push(uBuf);
      const bg = this.device.createBindGroup({
        layout: p.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: cellsBuf } },
          { binding: 2, resource: { buffer: this.weightBuffers.get("actor.embed.cell")! } },
          { binding: 3, resource: { buffer: this.weightBuffers.get("actor.embed.key")! } },
          { binding: 4, resource: { buffer: xBuf } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(p);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(a.width / 2 / 64), rows, 1);
      pass.end();
    }

    // 2. Transformer blocks (symmetric 6-sublayer).
    const dispatchSpatialSublayer = (
      subPrefix: string,
      sQkvTarget: GpuBufferLike,
      sKTarget: GpuBufferLike,
    ): void => {
      this.dispatchRmsNorm(enc, ephemeral, xBuf, null, normBuf, rows, a.width, a.rms_eps);
      this.dispatchGemm(enc, ephemeral, normBuf, `${subPrefix}.qkv.weight`, null, sQkvTarget, rows, 3 * sd, a.width);
      const uBuf = this.makeUniformMixed((dv) => {
        dv.setUint32(0, frames, true);
        dv.setUint32(4, a.keys, true);
        dv.setUint32(8, a.spatial_heads, true);
        dv.setUint32(12, a.spatial_head_dim, true);
        dv.setFloat32(16, a.rms_eps, true);
        dv.setUint32(20, 0, true);
        dv.setUint32(24, 0, true);
        dv.setUint32(28, 0, true);
      }, 32);
      ephemeral.push(uBuf);
      const normEntries = [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: sQkvTarget } },
        { binding: 2, resource: { buffer: this.weightBuffers.get(`${subPrefix}.q_norm`)! } },
        { binding: 3, resource: { buffer: this.weightBuffers.get(`${subPrefix}.k_norm`)! } },
        { binding: 4, resource: { buffer: sQBuf } },
        { binding: 5, resource: { buffer: sKTarget } },
      ];
      const attendEntries = [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: sQkvTarget } },
        { binding: 4, resource: { buffer: sQBuf } },
        { binding: 5, resource: { buffer: sKTarget } },
        { binding: 6, resource: { buffer: sAttnBuf } },
      ];
      const nPipe = this.pipelines.get("spatial_qk_norm")!;
      const aPipe = this.pipelines.get("spatial_mha_attend")!;
      const pass = enc.beginComputePass();
      pass.setPipeline(nPipe);
      pass.setBindGroup(0, this.device.createBindGroup({ layout: nPipe.getBindGroupLayout(0), entries: normEntries }));
      pass.dispatchWorkgroups(Math.ceil((rows * a.spatial_heads) / 64), 1, 1);
      pass.setPipeline(aPipe);
      pass.setBindGroup(0, this.device.createBindGroup({ layout: aPipe.getBindGroupLayout(0), entries: attendEntries }));
      pass.dispatchWorkgroups(Math.ceil((rows * a.spatial_heads) / 64), 1, 1);
      pass.end();
      this.dispatchGemm(enc, ephemeral, sAttnBuf, `${subPrefix}.output.weight`, null, projBuf, rows, a.width, sd);
      this.dispatchResidual(enc, ephemeral, xBuf, projBuf, rows * a.width);
    };

    const dispatchRelu2Ffn = (subPrefix: string): void => {
      this.dispatchRmsNorm(enc, ephemeral, xBuf, null, normBuf, rows, a.width, a.rms_eps);
      this.dispatchGemm(enc, ephemeral, normBuf, `${subPrefix}.up.weight`, null, ffnBuf, rows, a.ffn_width, a.width);
      const r2 = this.pipelines.get("relu2_inplace")!;
      const uBuf = this.makeUniformU32([rows * a.ffn_width, 0, 0, 0]);
      ephemeral.push(uBuf);
      const bg = this.device.createBindGroup({
        layout: r2.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: ffnBuf } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(r2);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil((rows * a.ffn_width) / 64), 1, 1);
      pass.end();
      this.dispatchGemm(enc, ephemeral, ffnBuf, `${subPrefix}.down.weight`, null, projBuf, rows, a.width, a.ffn_width);
      this.dispatchResidual(enc, ephemeral, xBuf, projBuf, rows * a.width);
    };

    for (let i = 0; i < a.layers; i++) {
      const pfx = `actor.blocks.${i}.`;
      const tKNewBuf = tapTK[i];
      const tVNewBuf = tapTV[i];
      const sKBuf = withOutcome ? tapSK[i] : tapSK[0];
      const sQkvBuf = withOutcome ? tapSQkv[i] : tapSQkv[0];

      // 1. Pre-temporal Spatial MHA + Pre-FFN
      dispatchSpatialSublayer(`${pfx}pre_spatial`, sQkvBuf, sKBuf);
      dispatchRelu2Ffn(`${pfx}pre_ffn`);

      // 2. Temporal GQA (write_ring = 0 here; ring commit runs atomically after all attention passes)
      this.dispatchRmsNorm(enc, ephemeral, xBuf, null, normBuf, rows, a.width, a.rms_eps);
      this.dispatchGemm(enc, ephemeral, normBuf, `${pfx}temporal.qkv.weight`, null, tQkvBuf, rows, tq + 2 * tkv, a.width);
      {
        const prep = this.pipelines.get("temporal_qk_norm_rope_write")!;
        const uBuf = this.makeUniformMixed((dv) => {
          dv.setUint32(0, frames, true);
          dv.setUint32(4, a.keys, true);
          dv.setUint32(8, a.temporal_heads, true);
          dv.setUint32(12, a.temporal_kv_heads, true);
          dv.setUint32(16, a.temporal_head_dim, true);
          dv.setUint32(20, ringCap, true);
          dv.setUint32(24, ring.position, true);
          dv.setUint32(28, i, true);
          dv.setUint32(32, 0, true);
          dv.setFloat32(36, a.rms_eps, true);
          dv.setFloat32(40, a.rope_base, true);
          dv.setUint32(44, 0, true);
        }, 48);
        ephemeral.push(uBuf);
        const bg = this.device.createBindGroup({
          layout: prep.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: tQkvBuf } },
            { binding: 2, resource: { buffer: this.weightBuffers.get(`${pfx}temporal.q_norm`)! } },
            { binding: 3, resource: { buffer: this.weightBuffers.get(`${pfx}temporal.k_norm`)! } },
            { binding: 4, resource: { buffer: tQBuf } },
            { binding: 5, resource: { buffer: tKNewBuf } },
            { binding: 6, resource: { buffer: tVNewBuf } },
            { binding: 7, resource: { buffer: ring.kvBuffer } },
          ],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(prep);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(rows / 64), 1, 1);
        pass.end();
      }
      {
        const attn = this.pipelines.get("temporal_gqa_attend")!;
        const uBuf = this.makeUniformU32([
          frames, a.keys, a.temporal_heads, a.temporal_kv_heads, a.temporal_head_dim,
          a.window, ringCap, ring.position, ring.validLength, i, 0, 0,
        ]);
        ephemeral.push(uBuf);
        const bg = this.device.createBindGroup({
          layout: attn.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: tQBuf } },
            { binding: 2, resource: { buffer: tKNewBuf } },
            { binding: 3, resource: { buffer: tVNewBuf } },
            { binding: 4, resource: { buffer: ring.kvBuffer } },
            { binding: 5, resource: { buffer: tAttnBuf } },
          ],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(attn);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((rows * a.temporal_heads) / 64), 1, 1);
        pass.end();
      }
      this.dispatchGemm(enc, ephemeral, tAttnBuf, `${pfx}temporal.output.weight`, null, projBuf, rows, a.width, tq);
      this.dispatchResidual(enc, ephemeral, xBuf, projBuf, rows * a.width);

      // 3. Mid-FFN + Post-temporal Spatial MHA (overwrites sQkvBuf/sKBuf for Outcome Decoder tap) + Post-FFN
      dispatchRelu2Ffn(`${pfx}mid_ffn`);
      dispatchSpatialSublayer(`${pfx}post_spatial`, sQkvBuf, sKBuf);
      dispatchRelu2Ffn(`${pfx}post_ffn`);
    }

    // 3. Final output norm + folded tile/global readout + masked FP32 softmax.
    this.dispatchRmsNorm(enc, ephemeral, xBuf, "actor.output_norm", normBuf, rows, a.width, a.rms_eps);
    this.dispatchSliceRows(enc, ephemeral, normBuf, tileRowsBuf, frames, a.keys, 0, a.tile_keys, a.width);
    this.dispatchSliceRows(enc, ephemeral, normBuf, regRowsBuf, frames, a.keys, a.keys - 1, 1, a.width);
    this.dispatchGemm(
      enc, ephemeral, tileRowsBuf, "actor.readout.tile.weight", "actor.readout.tile.bias",
      tileLogitsBuf, frames * a.tile_keys, a.tile_families, a.width,
    );
    this.dispatchGemm(
      enc, ephemeral, regRowsBuf, "actor.readout.global.weight", "actor.readout.global.bias",
      globalLogitsBuf, frames, a.global_actions, a.width,
    );
    {
      const sm = this.pipelines.get("readout_mask_softmax")!;
      const uBuf = this.makeUniformU32([frames, a.actions, a.tile_keys * a.tile_families, 0]);
      ephemeral.push(uBuf);
      const bg = this.device.createBindGroup({
        layout: sm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: tileLogitsBuf } },
          { binding: 2, resource: { buffer: globalLogitsBuf } },
          { binding: 3, resource: { buffer: maskBuf } },
          { binding: 4, resource: { buffer: logitsBuf } },
          { binding: 5, resource: { buffer: probsBuf } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(sm);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(frames, 1, 1);
      pass.end();
    }

    // 4. Optional Outcome Decoder cross-attending over actor temporal & spatial KV taps.
    let readOutAct: GpuBufferLike | null = null;
    let readOutTile: GpuBufferLike | null = null;
    let readState: GpuBufferLike | null = null;
    let outActBytes = 0;
    let outTileBytes = 0;
    if (withOutcome && this.manifest.outcome) {
      const o = this.manifest.outcome;
      const oX = this.allocStorage(rows * o.width * 4);
      const oNorm = this.allocStorage(rows * o.width * 4);
      const oProj = this.allocStorage(rows * o.width * 4);
      const oFfnA = this.allocStorage(rows * Math.max(2 * o.ffn_width, o.ffn_width) * 4);
      const oFfnB = this.allocStorage(rows * o.ffn_width * 4);
      const oTileRows = this.allocStorage(frames * a.tile_keys * o.width * 4);
      const oRegRows = this.allocStorage(frames * o.width * 4);
      const oTileAct = this.allocStorage(frames * a.tile_keys * a.tile_families * o.ending_classes * 4);
      const oGlobAct = this.allocStorage(frames * a.global_actions * o.ending_classes * 4);
      const oActProbs = this.allocStorage(frames * a.actions * o.ending_classes * 4);
      const ot = o.opponents * o.tile_danger_classes;
      const oTdRaw = this.allocStorage(frames * a.tile_keys * 2 * ot * 4);
      const oTdProbs = this.allocStorage(frames * this.manifest.riichi.physical_tiles * ot * 4);
      ephemeral.push(oX, oNorm, oProj, oFfnA, oFfnB, oTileRows, oRegRows, oTileAct, oGlobAct, oActProbs, oTdRaw, oTdProbs);

      // Outcome embedding + alpha rotation.
      {
        const p = this.pipelines.get("embed_and_rotate")!;
        const uBuf = this.makeUniformMixed((dv) => {
          dv.setUint32(0, frames, true);
          dv.setUint32(4, a.keys, true);
          dv.setUint32(8, a.slots, true);
          dv.setUint32(12, o.width, true);
          dv.setUint32(16, a.cell_vocab, true);
          dv.setFloat32(20, logAlpha, true);
          dv.setFloat32(24, a.rope_base, true);
          dv.setUint32(28, 0, true);
        }, 32);
        ephemeral.push(uBuf);
        const pass = enc.beginComputePass();
        pass.setPipeline(p);
        pass.setBindGroup(
          0,
          this.device.createBindGroup({
            layout: p.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: cellsBuf } },
              { binding: 2, resource: { buffer: this.weightBuffers.get("outcome.embed.cell")! } },
              { binding: 3, resource: { buffer: this.weightBuffers.get("outcome.embed.key")! } },
              { binding: 4, resource: { buffer: oX } },
            ],
          }),
        );
        pass.dispatchWorkgroups(Math.ceil(o.width / 2 / 64), rows, 1);
        pass.end();
      }

      for (let i = 0; i < a.layers; i++) {
        const pfx = `outcome.blocks.${i}.`;
        // Temporal cross-attention
        this.dispatchRmsNorm(enc, ephemeral, oX, null, oNorm, rows, o.width, a.rms_eps);
        this.dispatchGemm(enc, ephemeral, oNorm, `${pfx}temporal.query.weight`, null, tQBuf, rows, tq, o.width);
        {
          const qp = this.pipelines.get("outcome_q_prep")!;
          const uBuf = this.makeUniformMixed((dv) => {
            dv.setUint32(0, frames, true);
            dv.setUint32(4, a.keys, true);
            dv.setUint32(8, a.temporal_heads, true);
            dv.setUint32(12, a.temporal_head_dim, true);
            dv.setUint32(16, ring.position, true);
            dv.setUint32(20, o.qk_norm ? 1 : 0, true);
            dv.setUint32(24, 1, true);
            dv.setFloat32(28, a.rms_eps, true);
            dv.setFloat32(32, a.rope_base, true);
            dv.setUint32(36, 0, true);
            dv.setUint32(40, 0, true);
            dv.setUint32(44, 0, true);
          }, 48);
          ephemeral.push(uBuf);
          const qnBuf = o.qk_norm ? this.weightBuffers.get(`${pfx}temporal.q_norm`)! : this.zeroBiasBuffer;
          const pass = enc.beginComputePass();
          pass.setPipeline(qp);
          pass.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: qp.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uBuf } },
                { binding: 1, resource: { buffer: tQBuf } },
                { binding: 2, resource: { buffer: qnBuf } },
              ],
            }),
          );
          pass.dispatchWorkgroups(Math.ceil((rows * a.temporal_heads) / 64), 1, 1);
          pass.end();
        }
        {
          const attn = this.pipelines.get("temporal_gqa_attend")!;
          const uBuf = this.makeUniformU32([
            frames, a.keys, a.temporal_heads, a.temporal_kv_heads, a.temporal_head_dim,
            a.window, ringCap, ring.position, ring.validLength, i, 0, 0,
          ]);
          ephemeral.push(uBuf);
          const pass = enc.beginComputePass();
          pass.setPipeline(attn);
          pass.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: attn.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uBuf } },
                { binding: 1, resource: { buffer: tQBuf } },
                { binding: 2, resource: { buffer: tapTK[i] } },
                { binding: 3, resource: { buffer: tapTV[i] } },
                { binding: 4, resource: { buffer: ring.kvBuffer } },
                { binding: 5, resource: { buffer: tAttnBuf } },
              ],
            }),
          );
          pass.dispatchWorkgroups(Math.ceil((rows * a.temporal_heads) / 64), 1, 1);
          pass.end();
        }
        this.dispatchGemm(enc, ephemeral, tAttnBuf, `${pfx}temporal.output.weight`, null, oProj, rows, o.width, tq);
        this.dispatchResidual(enc, ephemeral, oX, oProj, rows * o.width);

        // Spatial cross-attention
        this.dispatchRmsNorm(enc, ephemeral, oX, null, oNorm, rows, o.width, a.rms_eps);
        this.dispatchGemm(enc, ephemeral, oNorm, `${pfx}spatial.query.weight`, null, sQBuf, rows, sd, o.width);
        if (o.qk_norm) {
          const qp = this.pipelines.get("outcome_q_prep")!;
          const uBuf = this.makeUniformMixed((dv) => {
            dv.setUint32(0, frames, true);
            dv.setUint32(4, a.keys, true);
            dv.setUint32(8, a.spatial_heads, true);
            dv.setUint32(12, a.spatial_head_dim, true);
            dv.setUint32(16, 0, true);
            dv.setUint32(20, 1, true);
            dv.setUint32(24, 0, true);
            dv.setFloat32(28, a.rms_eps, true);
            dv.setFloat32(32, a.rope_base, true);
            dv.setUint32(36, 0, true);
            dv.setUint32(40, 0, true);
            dv.setUint32(44, 0, true);
          }, 48);
          ephemeral.push(uBuf);
          const pass = enc.beginComputePass();
          pass.setPipeline(qp);
          pass.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: qp.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uBuf } },
                { binding: 1, resource: { buffer: sQBuf } },
                { binding: 2, resource: { buffer: this.weightBuffers.get(`${pfx}spatial.q_norm`)! } },
              ],
            }),
          );
          pass.dispatchWorkgroups(Math.ceil((rows * a.spatial_heads) / 64), 1, 1);
          pass.end();
        }
        {
          const aPipe = this.pipelines.get("spatial_mha_attend")!;
          const uBuf = this.makeUniformMixed((dv) => {
            dv.setUint32(0, frames, true);
            dv.setUint32(4, a.keys, true);
            dv.setUint32(8, a.spatial_heads, true);
            dv.setUint32(12, a.spatial_head_dim, true);
            dv.setFloat32(16, a.rms_eps, true);
            dv.setUint32(20, 0, true);
            dv.setUint32(24, 0, true);
            dv.setUint32(28, 0, true);
          }, 32);
          ephemeral.push(uBuf);
          const pass = enc.beginComputePass();
          pass.setPipeline(aPipe);
          pass.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: aPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uBuf } },
                { binding: 1, resource: { buffer: tapSQkv[i] } },
                { binding: 4, resource: { buffer: sQBuf } },
                { binding: 5, resource: { buffer: tapSK[i] } },
                { binding: 6, resource: { buffer: sAttnBuf } },
              ],
            }),
          );
          pass.dispatchWorkgroups(Math.ceil((rows * a.spatial_heads) / 64), 1, 1);
          pass.end();
        }
        this.dispatchGemm(enc, ephemeral, sAttnBuf, `${pfx}spatial.output.weight`, null, oProj, rows, o.width, sd);
        this.dispatchResidual(enc, ephemeral, oX, oProj, rows * o.width);

        // Outcome FFN (swiglu or relu2)
        this.dispatchRmsNorm(enc, ephemeral, oX, null, oNorm, rows, o.width, a.rms_eps);
        if (o.ffn_kind === "swiglu") {
          const gvBias = this.weightBuffers.has(`${pfx}ffn.gate_value.bias`) ? `${pfx}ffn.gate_value.bias` : null;
          const outBias = this.weightBuffers.has(`${pfx}ffn.output.bias`) ? `${pfx}ffn.output.bias` : null;
          this.dispatchGemm(enc, ephemeral, oNorm, `${pfx}ffn.gate_value.weight`, gvBias, oFfnA, rows, 2 * o.ffn_width, o.width);
          const sw = this.pipelines.get("swiglu_act")!;
          const uBuf = this.makeUniformU32([rows * o.ffn_width, o.ffn_width, 0, 0]);
          ephemeral.push(uBuf);
          const pass = enc.beginComputePass();
          pass.setPipeline(sw);
          pass.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: sw.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uBuf } },
                { binding: 1, resource: { buffer: oFfnB } },
                { binding: 2, resource: { buffer: oFfnA } },
              ],
            }),
          );
          pass.dispatchWorkgroups(Math.ceil((rows * o.ffn_width) / 64), 1, 1);
          pass.end();
          this.dispatchGemm(enc, ephemeral, oFfnB, `${pfx}ffn.output.weight`, outBias, oProj, rows, o.width, o.ffn_width);
        } else {
          this.dispatchGemm(enc, ephemeral, oNorm, `${pfx}ffn.up.weight`, null, oFfnB, rows, o.ffn_width, o.width);
          const r2 = this.pipelines.get("relu2_inplace")!;
          const uBuf = this.makeUniformU32([rows * o.ffn_width, 0, 0, 0]);
          ephemeral.push(uBuf);
          const pass = enc.beginComputePass();
          pass.setPipeline(r2);
          pass.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: r2.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uBuf } },
                { binding: 1, resource: { buffer: oFfnB } },
              ],
            }),
          );
          pass.dispatchWorkgroups(Math.ceil((rows * o.ffn_width) / 64), 1, 1);
          pass.end();
          this.dispatchGemm(enc, ephemeral, oFfnB, `${pfx}ffn.down.weight`, null, oProj, rows, o.width, o.ffn_width);
        }
        this.dispatchResidual(enc, ephemeral, oX, oProj, rows * o.width);
      }

      this.dispatchRmsNorm(enc, ephemeral, oX, "outcome.output_norm", oNorm, rows, o.width, a.rms_eps);
      this.dispatchSliceRows(enc, ephemeral, oNorm, oTileRows, frames, a.keys, 0, a.tile_keys, o.width);
      this.dispatchSliceRows(enc, ephemeral, oNorm, oRegRows, frames, a.keys, a.keys - 1, 1, o.width);
      this.dispatchGemm(
        enc, ephemeral, oTileRows, "outcome.readout.tile.weight", "outcome.readout.tile.bias",
        oTileAct, frames * a.tile_keys, a.tile_families * o.ending_classes, o.width,
      );
      this.dispatchGemm(
        enc, ephemeral, oRegRows, "outcome.readout.global.weight", "outcome.readout.global.bias",
        oGlobAct, frames, a.global_actions * o.ending_classes, o.width,
      );
      {
        const oaPipe = this.pipelines.get("outcome_action_softmax")!;
        const uBuf = this.makeUniformU32([frames, a.actions, a.tile_keys * a.tile_families, o.ending_classes]);
        ephemeral.push(uBuf);
        const pass = enc.beginComputePass();
        pass.setPipeline(oaPipe);
        pass.setBindGroup(
          0,
          this.device.createBindGroup({
            layout: oaPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: oTileAct } },
              { binding: 2, resource: { buffer: oGlobAct } },
              { binding: 3, resource: { buffer: maskBuf } },
              { binding: 4, resource: { buffer: oActProbs } },
            ],
          }),
        );
        pass.dispatchWorkgroups(Math.ceil((frames * a.actions) / 64), 1, 1);
        pass.end();
      }
      this.dispatchGemm(
        enc, ephemeral, oTileRows, "outcome.tile_danger.weight", "outcome.tile_danger.bias",
        oTdRaw, frames * a.tile_keys, 2 * ot, o.width,
      );
      {
        const tdPipe = this.pipelines.get("outcome_tile_danger_softmax")!;
        const uBuf = this.makeUniformU32([
          frames, a.tile_keys, this.manifest.riichi.red_tile_rows.length, o.opponents, o.tile_danger_classes, 0, 0, 0,
        ]);
        ephemeral.push(uBuf);
        const pass = enc.beginComputePass();
        pass.setPipeline(tdPipe);
        pass.setBindGroup(
          0,
          this.device.createBindGroup({
            layout: tdPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: oTdRaw } },
              { binding: 2, resource: { buffer: this.redRowsBuffer } },
              { binding: 3, resource: { buffer: oTdProbs } },
            ],
          }),
        );
        pass.dispatchWorkgroups(Math.ceil((frames * this.manifest.riichi.physical_tiles * o.opponents) / 64), 1, 1);
        pass.end();
      }

      // Both state heads read the normalized register. Share one readback.
      const valueBytes = frames * o.value_bins * 4;
      const value = this.allocStorage(valueBytes);
      const temperature = this.allocStorage(frames * 4);
      ephemeral.push(value, temperature);
      this.dispatchGemm(enc, ephemeral, oRegRows, "outcome.value.weight", "outcome.value.bias",
        value, frames, o.value_bins, o.width);
      this.dispatchGemm(enc, ephemeral, oRegRows, "outcome.temperature.weight", "outcome.temperature.bias",
        temperature, frames, 1, o.width);
      readState = this.device.createBuffer({ size: valueBytes + frames * 4, usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ });
      enc.copyBufferToBuffer(value, 0, readState, 0, valueBytes);
      enc.copyBufferToBuffer(temperature, 0, readState, valueBytes, frames * 4);

      outActBytes = frames * a.actions * o.ending_classes * 4;
      outTileBytes = frames * this.manifest.riichi.physical_tiles * ot * 4;
      readOutAct = this.device.createBuffer({ size: outActBytes, usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ });
      readOutTile = this.device.createBuffer({ size: outTileBytes, usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ });
      enc.copyBufferToBuffer(oActProbs, 0, readOutAct, 0, outActBytes);
      enc.copyBufferToBuffer(oTdProbs, 0, readOutTile, 0, outTileBytes);
    }

    // 5. Atomic post-attention Ring KV commit (commits only the retained final min(frames, ringCap) suffix).
    if (writeRing) {
      const rcPipe = this.pipelines.get("temporal_ring_commit")!;
      const keepFrames = Math.min(frames, ringCap);
      const kvTotal = keepFrames * a.keys * a.temporal_kv_heads * a.temporal_head_dim;
      for (let i = 0; i < a.layers; i++) {
        const uBuf = this.makeUniformU32([
          frames, a.keys, a.temporal_kv_heads, a.temporal_head_dim, ringCap, ring.position, i, 0,
        ]);
        ephemeral.push(uBuf);
        const pass = enc.beginComputePass();
        pass.setPipeline(rcPipe);
        pass.setBindGroup(
          0,
          this.device.createBindGroup({
            layout: rcPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: tapTK[i] } },
              { binding: 2, resource: { buffer: tapTV[i] } },
              { binding: 3, resource: { buffer: ring.kvBuffer } },
            ],
          }),
        );
        pass.dispatchWorkgroups(Math.ceil(kvTotal / 64), 1, 1);
        pass.end();
      }
    }

    // Readback buffers for logits & probs (plus optional outcome predictions).
    const outBytes = frames * a.actions * 4;
    const readLogits = this.device.createBuffer({ size: outBytes, usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ });
    const readProbs = this.device.createBuffer({ size: outBytes, usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ });
    enc.copyBufferToBuffer(logitsBuf, 0, readLogits, 0, outBytes);
    enc.copyBufferToBuffer(probsBuf, 0, readProbs, 0, outBytes);
    this.device.queue.submit([enc.finish()]);

    const mapJobs: Promise<void>[] = [readLogits.mapAsync(GPU_MAP_READ), readProbs.mapAsync(GPU_MAP_READ)];
    if (readOutAct && readOutTile && readState) {
      mapJobs.push(readOutAct.mapAsync(GPU_MAP_READ), readOutTile.mapAsync(GPU_MAP_READ), readState.mapAsync(GPU_MAP_READ));
    }
    await Promise.all(mapJobs);

    const logits = new Float32Array(readLogits.getMappedRange(0, outBytes).slice(0));
    const probabilities = new Float32Array(readProbs.getMappedRange(0, outBytes).slice(0));
    readLogits.unmap();
    readProbs.unmap();
    readLogits.destroy();
    readProbs.destroy();

    let outcomeActionProbs: Float32Array | undefined;
    let outcomeTileDanger: Float32Array | undefined;
    let outcomeValueProbs: Float32Array | undefined;
    let outcomeTemperature: Float32Array | undefined;
    if (readOutAct && readOutTile && readState) {
      outcomeActionProbs = new Float32Array(readOutAct.getMappedRange(0, outActBytes).slice(0));
      outcomeTileDanger = new Float32Array(readOutTile.getMappedRange(0, outTileBytes).slice(0));
      const o = this.manifest.outcome!;
      const state = new Float32Array(readState.getMappedRange(0, frames * (o.value_bins + 1) * 4).slice(0));
      outcomeValueProbs = state.subarray(0, frames * o.value_bins);
      outcomeTemperature = state.subarray(frames * o.value_bins);
      normalizeState(o, outcomeValueProbs, outcomeTemperature);
      readState.unmap();
      readState.destroy();
      readOutAct.unmap();
      readOutTile.unmap();
      readOutAct.destroy();
      readOutTile.destroy();
    }
    for (const buf of ephemeral) buf.destroy();

    if (writeRing) {
      ring.position += frames;
      ring.validLength = Math.min(ring.validLength + frames, ringCap);
    }

    return { frames, logits, probabilities, outcomeActionProbs, outcomeTileDanger, outcomeValueProbs, outcomeTemperature };
  }

  public async advance(
    ring: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
  ): Promise<ForwardOutput> {
    return this.runCore(ring as WebGpuRing, cells, legalMasks, frames, true, withOutcome);
  }

  public async probe(
    parentRing: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
  ): Promise<ForwardOutput> {
    return this.runCore(parentRing as WebGpuRing, cells, legalMasks, frames, false, withOutcome);
  }

  public destroy(): void {
    for (const buf of this.weightBuffers.values()) buf.destroy();
    this.weightBuffers.clear();
    this.zeroBiasBuffer.destroy();
    this.redRowsBuffer.destroy();
    this.device.destroy();
  }
}
