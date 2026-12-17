import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  Riichi3P,
  Riichi4P,
  MikiriWorkerController,
  REQUIRED_WGSL_ENTRY_POINTS,
  ReferenceMikiriBackend,
  WebGpuMikiriBackend,
  type GpuDeviceLike,
  type MikiriManifest,
  type WorkerRequest,
  type WorkerResponse,
  type WorkerTransport,
  defaultCacheKey,
  loadModelBytesWithCache,
  packBf16AsU32,
  parseMikiriPackage,
  sha256Hex,
  unpackBf16ToF32,
} from "../src/index.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const WGSL_PATH = resolve(__dirname, "../wgsl/mikiri_v1.wgsl");

const selection = { bot: "B" };

function buildSyntheticMikiriPackage(
  game: "riichi_4p" | "riichi_3p",
  options?: { matrixDtype?: "bf16" | "fp32"; withOutcome?: boolean; ffnKind?: "swiglu" | "relu2"; badRedRows?: number[] },
): Uint8Array {
  const is3p = game === "riichi_3p";
  const matrixDtype = options?.matrixDtype ?? "bf16";
  const withOutcome = options?.withOutcome ?? false;
  const ffnKind = options?.ffnKind ?? "swiglu";
  const players = is3p ? 3 : 4;
  const tileKeys = is3p ? 27 : 34;
  const keys = tileKeys + players + 1;
  const slots = is3p ? 60 : 72;
  const cellVocab = is3p ? 1265 : 1451;
  const tileFamilies = is3p ? 15 : 20;
  const actions = tileKeys * tileFamilies + 4;
  const redRows = options?.badRedRows ?? (is3p ? [6, 15] : [4, 13, 22]);
  const tileTypes = is3p ? [0, ...Array.from({ length: 26 }, (_, i) => i + 8)] : Array.from({ length: 34 }, (_, i) => i);

  const width = 8;
  const ffnWidth = 16;
  const tHeads = 2;
  const tKv = 1;
  const tDim = 4;
  const sHeads = 2;
  const sDim = 4;
  const tq = tHeads * tDim;
  const tkv = tKv * tDim;
  const sd = sHeads * sDim;

  const manifest: MikiriManifest = {
    schema: "mikiri_v1",
    release: is3p ? "sample-three" : "sample-four",
    game,
    encoding: is3p ? "riichi-3p-2612" : "riichi-4p-2612",
    matrix_dtype: matrixDtype,
    actor: {
      layers: 1,
      width,
      temporal_heads: tHeads,
      temporal_kv_heads: tKv,
      temporal_head_dim: tDim,
      spatial_heads: sHeads,
      spatial_head_dim: sDim,
      ffn_width: ffnWidth,
      window: 4,
      keys,
      tile_keys: tileKeys,
      slots,
      cell_vocab: cellVocab,
      tile_families: tileFamilies,
      global_actions: 4,
      actions,
      rms_eps: 1e-6,
      rope_base: 10000.0,
    },
    riichi: {
      players,
      tile_types: tileTypes,
      red_tile_rows: redRows,
      physical_tiles: tileTypes.length + redRows.length,
      has_chi: !is3p,
      has_kita: is3p,
      reward_fields: players,
    },
    outcome: withOutcome
      ? {
          width: 8,
          ffn_width: 12,
          ffn_kind: ffnKind,
          qk_norm: false,
          ending_classes: 6,
          opponents: players - 1,
          tile_danger_classes: 4,
          value_bins: 64,
          value_support: [-6, 9],
          temperature_outputs: 1,
          temperature_unit: 1 / 512,
        }
      : null,
  };

  const md = matrixDtype === "bf16" ? "BF16" : "F32";
  const entries: Array<{ name: string; dtype: "F32" | "BF16"; shape: number[]; fill: number }> = [
    { name: "actor.embed.cell", dtype: "F32", shape: [cellVocab, width], fill: 0.05 },
    { name: "actor.embed.key", dtype: "F32", shape: [keys, width], fill: 0.02 },
    { name: "actor.blocks.0.pre_spatial.qkv.weight", dtype: md, shape: [3 * sd, width], fill: 0.1 },
    { name: "actor.blocks.0.pre_spatial.output.weight", dtype: md, shape: [width, sd], fill: 0.1 },
    { name: "actor.blocks.0.pre_spatial.q_norm", dtype: "F32", shape: [sDim], fill: 1.0 },
    { name: "actor.blocks.0.pre_spatial.k_norm", dtype: "F32", shape: [sDim], fill: 1.0 },
    { name: "actor.blocks.0.pre_ffn.up.weight", dtype: md, shape: [ffnWidth, width], fill: 0.1 },
    { name: "actor.blocks.0.pre_ffn.down.weight", dtype: md, shape: [width, ffnWidth], fill: 0.1 },
    { name: "actor.blocks.0.temporal.qkv.weight", dtype: md, shape: [tq + 2 * tkv, width], fill: 0.1 },
    { name: "actor.blocks.0.temporal.output.weight", dtype: md, shape: [width, tq], fill: 0.1 },
    { name: "actor.blocks.0.temporal.q_norm", dtype: "F32", shape: [tDim], fill: 1.0 },
    { name: "actor.blocks.0.temporal.k_norm", dtype: "F32", shape: [tDim], fill: 1.0 },
    { name: "actor.blocks.0.mid_ffn.up.weight", dtype: md, shape: [ffnWidth, width], fill: 0.1 },
    { name: "actor.blocks.0.mid_ffn.down.weight", dtype: md, shape: [width, ffnWidth], fill: 0.1 },
    { name: "actor.blocks.0.post_spatial.qkv.weight", dtype: md, shape: [3 * sd, width], fill: 0.1 },
    { name: "actor.blocks.0.post_spatial.output.weight", dtype: md, shape: [width, sd], fill: 0.1 },
    { name: "actor.blocks.0.post_spatial.q_norm", dtype: "F32", shape: [sDim], fill: 1.0 },
    { name: "actor.blocks.0.post_spatial.k_norm", dtype: "F32", shape: [sDim], fill: 1.0 },
    { name: "actor.blocks.0.post_ffn.up.weight", dtype: md, shape: [ffnWidth, width], fill: 0.1 },
    { name: "actor.blocks.0.post_ffn.down.weight", dtype: md, shape: [width, ffnWidth], fill: 0.1 },
    { name: "actor.output_norm", dtype: "F32", shape: [width], fill: 1.0 },
    { name: "actor.readout.tile.weight", dtype: md, shape: [tileFamilies, width], fill: 0.05 },
    { name: "actor.readout.tile.bias", dtype: "F32", shape: [tileFamilies], fill: 0.0 },
    { name: "actor.readout.global.weight", dtype: md, shape: [4, width], fill: 0.05 },
    { name: "actor.readout.global.bias", dtype: "F32", shape: [4], fill: 0.0 },
  ];

  if (withOutcome && manifest.outcome) {
    const o = manifest.outcome;
    const ot = o.opponents * o.tile_danger_classes;
    entries.push(
      { name: "outcome.embed.cell", dtype: "F32", shape: [cellVocab, o.width], fill: 0.04 },
      { name: "outcome.embed.key", dtype: "F32", shape: [keys, o.width], fill: 0.02 },
      { name: "outcome.blocks.0.temporal.query.weight", dtype: md, shape: [tq, o.width], fill: 0.08 },
      { name: "outcome.blocks.0.temporal.output.weight", dtype: md, shape: [o.width, tq], fill: 0.08 },
      { name: "outcome.blocks.0.spatial.query.weight", dtype: md, shape: [sd, o.width], fill: 0.08 },
      { name: "outcome.blocks.0.spatial.output.weight", dtype: md, shape: [o.width, sd], fill: 0.08 },
      ...(ffnKind === "swiglu"
        ? [
            { name: "outcome.blocks.0.ffn.gate_value.weight", dtype: md, shape: [2 * o.ffn_width, o.width], fill: 0.08 },
            { name: "outcome.blocks.0.ffn.output.weight", dtype: md, shape: [o.width, o.ffn_width], fill: 0.08 },
          ]
        : [
            { name: "outcome.blocks.0.ffn.up.weight", dtype: md, shape: [o.ffn_width, o.width], fill: 0.08 },
            { name: "outcome.blocks.0.ffn.down.weight", dtype: md, shape: [o.width, o.ffn_width], fill: 0.08 },
          ]) satisfies typeof entries,
      { name: "outcome.output_norm", dtype: "F32", shape: [o.width], fill: 1.0 },
      { name: "outcome.readout.tile.weight", dtype: md, shape: [tileFamilies * o.ending_classes, o.width], fill: 0.05 },
      { name: "outcome.readout.tile.bias", dtype: "F32", shape: [tileFamilies * o.ending_classes], fill: 0.0 },
      { name: "outcome.readout.global.weight", dtype: md, shape: [4 * o.ending_classes, o.width], fill: 0.05 },
      { name: "outcome.readout.global.bias", dtype: "F32", shape: [4 * o.ending_classes], fill: 0.0 },
      { name: "outcome.value.weight", dtype: md, shape: [o.value_bins, o.width], fill: 0.05 },
      { name: "outcome.value.bias", dtype: "F32", shape: [o.value_bins], fill: 0.0 },
      { name: "outcome.temperature.weight", dtype: md, shape: [1, o.width], fill: 0.0 },
      { name: "outcome.temperature.bias", dtype: "F32", shape: [1], fill: Math.log(2) },
      { name: "outcome.tile_danger.weight", dtype: md, shape: [2 * ot, o.width], fill: 0.05 },
      { name: "outcome.tile_danger.bias", dtype: "F32", shape: [2 * ot], fill: 0.0 },
    );
  }

  const headerObj: Record<string, unknown> = { __metadata__: { mikiri: JSON.stringify(manifest) } };
  const chunks: Uint8Array[] = [];
  let cursor = 0;
  for (const e of entries) {
    const numel = e.shape.reduce((a, b) => a * b, 1);
    const bytesPer = e.dtype === "F32" ? 4 : 2;
    const raw = new Uint8Array(numel * bytesPer);
    const dv = new DataView(raw.buffer);
    const f32Tmp = new Float32Array(1);
    const u32Tmp = new Uint32Array(f32Tmp.buffer);
    for (let i = 0; i < numel; i++) {
      const val = e.fill * (1 + ((i % 7) - 3) * 0.1);
      if (e.dtype === "F32") {
        dv.setFloat32(i * 4, val, true);
      } else {
        f32Tmp[0] = val;
        dv.setUint16(i * 2, u32Tmp[0] >>> 16, true);
      }
    }
    headerObj[e.name] = { dtype: e.dtype, shape: e.shape, data_offsets: [cursor, cursor + raw.byteLength] };
    chunks.push(raw);
    cursor += raw.byteLength;
  }

  let headerJson = JSON.stringify(headerObj);
  let headerBytes = new TextEncoder().encode(headerJson);
  const pad = (64 - ((8 + headerBytes.byteLength) % 64)) % 64;
  if (pad > 0) {
    headerJson = headerJson.slice(0, -1) + " ".repeat(pad) + "}";
    headerBytes = new TextEncoder().encode(headerJson);
  }
  const total = new Uint8Array(8 + headerBytes.byteLength + cursor);
  new DataView(total.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  total.set(headerBytes, 8);
  let off = 8 + headerBytes.byteLength;
  for (const c of chunks) {
    total.set(c, off);
    off += c.byteLength;
  }
  return total;
}

test("unpackBf16ToF32 and packBf16AsU32 match exact IEEE-754 bit-shift semantics", () => {
  // 1.0 (0x3F80), -1.0 (0xBF80), 3.140625 (0x4049), 0.0 (0x0000), -0.0 (0x8000)
  const raw = new Uint8Array([0x80, 0x3f, 0x80, 0xbf, 0x49, 0x40, 0x00, 0x00, 0x00, 0x80]);
  const f32 = unpackBf16ToF32(raw);
  assert.equal(f32.length, 5);
  assert.equal(f32[0], 1.0);
  assert.equal(f32[1], -1.0);
  assert.equal(f32[2], 3.140625);
  assert.equal(f32[3], 0.0);
  assert.ok(Object.is(f32[4], -0.0));

  const packed = packBf16AsU32(raw);
  assert.equal(packed.length, 3);
  assert.equal(packed[0], 0xbf803f80);
  assert.equal(packed[1], 0x00004049);
  assert.equal(packed[2], 0x00008000);
});

test("parseMikiriPackage validates 4P/3P packages and rejects out-of-range red_tile_rows", () => {
  const pkg4 = parseMikiriPackage(buildSyntheticMikiriPackage("riichi_4p", { withOutcome: true }));
  assert.equal(pkg4.manifest.encoding, Riichi4P.encoding);
  assert.equal(pkg4.manifest.release, "sample-four");
  assert.equal(pkg4.manifest.actor.actions, 684);
  assert.equal(pkg4.manifest.outcome?.ffn_kind, "swiglu");
  assert.equal(pkg4.dataStart % 64, 0);

  const pkg3 = parseMikiriPackage(buildSyntheticMikiriPackage("riichi_3p", { withOutcome: true, ffnKind: "relu2" }));
  assert.equal(pkg3.manifest.encoding, Riichi3P.encoding);
  assert.equal(pkg3.manifest.release, "sample-three");
  assert.equal(pkg3.manifest.actor.actions, 409);
  assert.equal(pkg3.manifest.outcome?.ffn_kind, "relu2");

  for (const badRows of [[-1, 13, 22], [4, 13, 34], [1000, 13, 22]]) {
    const badBuf = buildSyntheticMikiriPackage("riichi_4p", { badRedRows: badRows });
    assert.throws(() => parseMikiriPackage(badBuf), /red_tile_rows/);
  }
  assert.throws(() => parseMikiriPackage(new Uint8Array([1, 2, 3])), /truncated/);
});

test("mikiri_v1.wgsl exposes all required compute entry points and FP32 ReLU^2 + BF16 bitcast", () => {
  const wgsl = readFileSync(WGSL_PATH, "utf-8");
  for (const ep of REQUIRED_WGSL_ENTRY_POINTS) {
    const re = new RegExp(`@compute\\s+@workgroup_size\\([^)]+\\)\\s+fn\\s+${ep}\\b`);
    assert.match(wgsl, re, `Missing @compute entry point '${ep}' in mikiri_v1.wgsl`);
  }
  assert.match(wgsl, /bitcast<f32>/, "WGSL must unpack BF16 via bitcast<f32>");
  assert.match(wgsl, /let v = max\(elem_x\[i\], 0\.0\);\s+elem_x\[i\] = v \* v;/, "ReLU^2 must square in FP32");
  // Ensure no select() eagerly evaluates a potentially out-of-bounds buffer load or unpack_bf16_at().
  assert.doesNotMatch(
    wgsl,
    /select\([^;]*(?:gemm_a|gemm_b_f32|unpack_bf16_at|sm_tile_logits|sm_global_logits|oa_tile_logits|oa_global_logits|td_red_rows)/,
    "WGSL select() must not wrap conditional buffer loads",
  );
});

const EXPECTED_WGSL_BINDINGS: Record<string, number[]> = {
  embed_and_rotate: [0, 1, 2, 3, 4],
  rmsnorm: [0, 1, 2, 3],
  gemm_bf16: [0, 1, 2, 3, 4],
  gemm_f32: [0, 1, 3, 4, 5],
  temporal_qk_norm_rope_write: [0, 1, 2, 3, 4, 5, 6, 7],
  temporal_gqa_attend: [0, 1, 2, 3, 4, 5],
  temporal_ring_commit: [0, 1, 2, 3],
  spatial_qk_norm: [0, 1, 2, 3, 4, 5],
  spatial_mha_attend: [0, 1, 4, 5, 6],
  relu2_inplace: [0, 1],
  swiglu_act: [0, 1, 2],
  residual_add: [0, 1, 2],
  extract_key_rows: [0, 1, 2],
  readout_mask_softmax: [0, 1, 2, 3, 4, 5],
  outcome_q_prep: [0, 1, 2],
  outcome_action_softmax: [0, 1, 2, 3, 4],
  outcome_tile_danger_softmax: [0, 1, 2, 3],
};

test("WebGpuMikiriBackend matches auto bind-group layouts, Outcome Decoder, and suffix ring commit", async () => {
  const wgsl = readFileSync(WGSL_PATH, "utf-8");
  const dispatched: Array<{ ep: string; wgX: number }> = [];

  const mockDevice: GpuDeviceLike = {
    createShaderModule: () => ({}),
    createComputePipeline: (desc) => ({
      entryPoint: desc.compute.entryPoint,
      getBindGroupLayout: (idx: number) => {
        assert.equal(idx, 0);
        return { entryPoint: desc.compute.entryPoint };
      },
    }) as unknown as { getBindGroupLayout(i: number): unknown },
    createBuffer: (desc) => {
      const backing = new ArrayBuffer(desc.size);
      return {
        size: desc.size,
        mapAsync: async () => {},
        getMappedRange: (off = 0, sz = desc.size) => backing.slice(off, off + sz),
        unmap: () => {},
        destroy: () => {},
      };
    },
    createBindGroup: (desc) => {
      const ep = (desc.layout as { entryPoint: string }).entryPoint;
      const expected = EXPECTED_WGSL_BINDINGS[ep];
      assert.ok(expected, `Unexpected WGSL entryPoint '${ep}'`);
      const actual = desc.entries.map((e) => e.binding).sort((x, y) => x - y);
      assert.deepEqual(
        actual,
        expected,
        `Bind group mismatch for '${ep}': got [${actual.join(",")}], expected [${expected.join(",")}]`,
      );
      return {};
    },
    createCommandEncoder: () => ({
      beginComputePass: () => {
        let cur = "";
        return {
          setPipeline: (p) => { cur = (p as unknown as { entryPoint: string }).entryPoint; },
          setBindGroup: () => {},
          dispatchWorkgroups: (x: number) => { dispatched.push({ ep: cur, wgX: x }); },
          end: () => {},
        };
      },
      copyBufferToBuffer: () => {},
      finish: () => ({}),
    }),
    queue: { writeBuffer: () => {}, submit: () => {} },
    destroy: () => {},
  };

  // Inject mock navigator.gpu temporarily.
  const origNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { gpu: { requestAdapter: async () => ({ requestDevice: async () => mockDevice }) } },
  });
  try {
    assert.equal(await WebGpuMikiriBackend.isSupported(), true);

    for (const cfg of [
      { game: "riichi_4p" as const, matrixDtype: "bf16" as const, ffnKind: "swiglu" as const },
      { game: "riichi_3p" as const, matrixDtype: "fp32" as const, ffnKind: "relu2" as const },
    ]) {
      const pkg = parseMikiriPackage(
        buildSyntheticMikiriPackage(cfg.game, {
          matrixDtype: cfg.matrixDtype,
          withOutcome: true,
          ffnKind: cfg.ffnKind,
        }),
      );
      const backend = await WebGpuMikiriBackend.create(pkg, wgsl);
      const ring = backend.createRing();
      const a = pkg.manifest.actor;
      const cells = new Int16Array(a.keys * a.slots).fill(-1);
      const mask = new Uint8Array(a.actions);
      mask[0] = 1;

      await backend.probe(ring, cells, mask, 1, false);
      assert.equal(ring.position, 0);

      // 1. advance with outcome: strict layout validation + outcome kernels + atomic temporal_ring_commit AFTER attention.
      dispatched.length = 0;
      const advOut = await backend.advance(ring, cells, mask, 1, true);
      assert.equal(ring.position, 1);
      assert.equal(ring.validLength, 1);
      assert.ok(advOut.outcomeActionProbs);
      assert.ok(advOut.outcomeTileDanger);
      assert.equal(advOut.outcomeValueProbs!.length, advOut.frames * 64);
      assert.equal(advOut.outcomeTemperature!.length, advOut.frames);
      const eps = dispatched.map((d) => d.ep);
      assert.ok(eps.includes("outcome_action_softmax"));
      assert.ok(eps.includes("outcome_tile_danger_softmax"));
      const lastAttn = eps.lastIndexOf("temporal_gqa_attend");
      const firstCommit = eps.indexOf("temporal_ring_commit");
      assert.ok(firstCommit > lastAttn, "temporal_ring_commit must execute AFTER all temporal_gqa_attend passes");

      // 2. Oversized chunk (frames > ringCap): temporal_ring_commit must only commit the retained ringCap suffix.
      const ringCap = Math.max(1, a.window - 1);
      const oversizedFrames = ringCap + 2;
      const bigCells = new Int16Array(oversizedFrames * a.keys * a.slots).fill(-1);
      const bigMasks = new Uint8Array(oversizedFrames * a.actions);
      for (let f = 0; f < oversizedFrames; f++) bigMasks[f * a.actions] = 1;
      dispatched.length = 0;
      await backend.advance(ring, bigCells, bigMasks, oversizedFrames, false);
      const commits = dispatched.filter((d) => d.ep === "temporal_ring_commit");
      assert.equal(commits.length, a.layers);
      const expectedWg = Math.ceil((ringCap * a.keys * a.temporal_kv_heads * a.temporal_head_dim) / 64);
      for (const c of commits) {
        assert.equal(c.wgX, expectedWg, "Oversized chunk must commit only min(frames, ringCap) frames");
      }

      // 3. probe with outcome: read-only, zero temporal_ring_commit dispatches, parent position preserved.
      const posBeforeProbe = ring.position;
      dispatched.length = 0;
      await backend.probe(ring, cells, mask, 1, true);
      assert.equal(ring.position, posBeforeProbe);
      assert.equal(dispatched.some((d) => d.ep === "temporal_ring_commit"), false);
      ring.destroy();
      backend.destroy();
    }
  } finally {
    if (origNav) Object.defineProperty(globalThis, "navigator", origNav);
    else delete (globalThis as { navigator?: unknown }).navigator;
  }
});

test("BF16 reference attention uses the same values across request boundaries", async () => {
  const pkg = parseMikiriPackage(buildSyntheticMikiriPackage("riichi_4p", { matrixDtype: "bf16" }));
  const backend = new ReferenceMikiriBackend(pkg);
  const { keys, slots, actions } = pkg.manifest.actor;
  const cells = new Int16Array(9 * keys * slots);
  for (let i = 0; i < cells.length; i++) cells[i] = i % 101;
  const mask = new Uint8Array(9 * actions).fill(1);
  const cold = backend.createRing();
  const warm = backend.createRing();
  const all = await backend.advance(cold, cells, mask, 9, false);
  const cut = 3 * keys * slots;
  await backend.advance(warm, cells.subarray(0, cut), mask.subarray(0, 3 * actions), 3, false);
  const tail = await backend.advance(warm, cells.subarray(cut), mask.subarray(3 * actions), 6, false);
  for (let i = 0; i < tail.logits.length; i++) {
    assert.ok(Math.abs(tail.logits[i] - all.logits[i + 3 * actions]) <= 1e-6);
  }
  cold.destroy();
  warm.destroy();
  backend.destroy();
});

test("Direct reference probes leave the ring intact", async () => {
  const pkg = parseMikiriPackage(buildSyntheticMikiriPackage("riichi_3p"));
  const backend = new ReferenceMikiriBackend(pkg);
  const ring = backend.createRing();
  const a = pkg.manifest.actor;
  const cells = new Int16Array(a.keys * a.slots).fill(-1);
  const mask = new Uint8Array(a.actions);
  mask[0] = 1;
  await backend.probe(ring, cells, mask, 1, false);
  assert.equal(ring.position, 0);
  ring.destroy();
  backend.destroy();
});

test("Hybrid worker feed & probe produce executable MJAI replies, atomic riichi, outcome, and live-ring probe", async () => {
  const bytes4p = buildSyntheticMikiriPackage("riichi_4p", { withOutcome: true, ffnKind: "swiglu" });

  // Synthetic ES module implementing WasmModuleLike with an in-memory heap to verify the exact hybrid
  // WebGPU/Reference + WASM-encoder protocol inside MikiriWorkerController.
  const mockWasmSource = `
    export default async function createMockWasm() {
      const buf = new ArrayBuffer(2 * 1024 * 1024);
      const HEAPU8 = new Uint8Array(buf);
      const HEAP16 = new Int16Array(buf);
      const HEAP32 = new Int32Array(buf);
      const HEAPF32 = new Float32Array(buf);
      let nextPtr = 64;
      const alloc = (bytes) => {
        const p = (nextPtr + 7) & ~7;
        nextPtr = p + Math.max(8, bytes);
        return p;
      };
      const readStr = (ptr) => {
        let end = ptr;
        while (HEAPU8[end] !== 0) end++;
        return new TextDecoder().decode(HEAPU8.subarray(ptr, end));
      };
      const writeStr = (s) => {
        const enc = new TextEncoder().encode(s);
        const p = alloc(enc.byteLength + 1);
        HEAPU8.set(enc, p);
        HEAPU8[p + enc.byteLength] = 0;
        return p;
      };
      let pendingRiichi = false;
      const probeLogitsObserved = [];
      globalThis.__mikiriMockState = { probeLogitsObserved };
      return {
        HEAPU8, HEAP16, HEAP32, HEAPF32,
        _malloc: alloc,
        _free: () => {},
        _mikiri_last_error: () => writeStr(""),
        _mikiri_model_load_bytes: () => 1,
        _mikiri_model_destroy: () => {},
        _mikiri_session_create_v2: (_model, _seat, _eastOnly, botPtr) => {
          globalThis.__mikiriMockState.bot = readStr(botPtr);
          return 2;
        },
        _mikiri_session_destroy: () => {},
        _mikiri_session_reset_hand: () => { pendingRiichi = false; },
        _mikiri_session_feed_json: () => { throw new Error("hybrid mode must not call full WASM feed"); },
        _mikiri_session_probe_json: () => { throw new Error("hybrid mode must not call full WASM probe"); },
        _mikiri_session_consume_pending_riichi_json: (_sess, evPtr, frames) => {
          const ev = JSON.parse(readStr(evPtr));
          if (pendingRiichi && ev.type === "reach" && ev.actor === 0) {
            pendingRiichi = false;
            return writeStr(JSON.stringify({
              acted: true,
              frames_consumed: frames,
              chosen_action: 4,
              reply: { type: "dahai", actor: 0, pai: "1m", tsumogiri: false },
              top_k: [],
            }));
          }
          return writeStr("");
        },
        _mikiri_session_apply_and_project: (_sess, evPtr, cellsPtr, maskPtr, emitPtr, resetPtr) => {
          const ev = JSON.parse(readStr(evPtr));
          HEAP32[resetPtr >> 2] = ev.type === "start_kyoku" ? 1 : 0;
          const emit = ev.type === "tsumo" || ev.type === "dahai";
          HEAP32[emitPtr >> 2] = emit ? 1 : 0;
          if (emit) {
            HEAP16.fill(-1, cellsPtr >> 1, (cellsPtr >> 1) + 39 * 72);
            for (let k = 0; k < 39; ++k) HEAP16[(cellsPtr >> 1) + k * 72] = ev.type === "tsumo" ? 1 : 2;
            HEAPU8.fill(0, maskPtr, maskPtr + 684);
            if (ev.type === "tsumo" && ev.actor === 0) {
              HEAPU8[maskPtr + 4] = 1; // atomic reach+dahai 1m
            } else {
              HEAPU8[maskPtr + 683] = 1; // NOOP (non-acting frame)
            }
          }
          return 0;
        },
        _mikiri_session_project_probe: (_sess, jsonPtr, _maxFrames, cellsPtr, masksPtr, outFramesPtr, outResetPtr) => {
          const parsed = JSON.parse(readStr(jsonPtr));
          const list = Array.isArray(parsed) ? parsed : [parsed];
          HEAP32[outResetPtr >> 2] = 0;
          HEAP32[outFramesPtr >> 2] = list.length;
          for (let f = 0; f < list.length; f++) {
            const cOff = (cellsPtr >> 1) + f * 39 * 72;
            HEAP16.fill(-1, cOff, cOff + 39 * 72);
            HEAP16[cOff] = 3 + f;
            const mOff = masksPtr + f * 684;
            HEAPU8.fill(0, mOff, mOff + 684);
            HEAPU8.fill(1, mOff, mOff + 682);
          }
          return 0;
        },
        _mikiri_session_format_external_result_json: (
          _sess, logitsPtr, probsPtr, maskPtr, frames, isLive, probeJsonPtr, oaPtr, tdPtr, valuePtr, tempPtr,
        ) => {
          const isNoop = HEAPU8[maskPtr + 683] !== 0;
          const logits0 = HEAPF32[(logitsPtr >> 2) + 0];
          const logits4 = HEAPF32[(logitsPtr >> 2) + 4];
          const probs4 = HEAPF32[(probsPtr >> 2) + 4];
          if (!isLive) {
            probeLogitsObserved.push({ logits: Array.from(HEAPF32.subarray(logitsPtr >> 2, (logitsPtr >> 2) + 682)), probeJson: probeJsonPtr ? readStr(probeJsonPtr) : "" });
          } else if (!isNoop) {
            pendingRiichi = true;
          }
          const state = valuePtr && tempPtr ? {
            value_probs: Array.from(HEAPF32.subarray(valuePtr >> 2, (valuePtr >> 2) + 64)),
            temperature: HEAPF32[tempPtr >> 2],
          } : {};
          const tileDanger = tdPtr
            ? {
                physical_tiles: 37,
                opponents: 3,
                classes: 7,
                probs: Array.from(HEAPF32.subarray(tdPtr >> 2, (tdPtr >> 2) + 37 * 3 * 7)),
              }
            : undefined;
          if (isNoop) {
            return writeStr(JSON.stringify({
              acted: false,
              frames_consumed: frames,
              chosen_action: -1,
              reply: null,
              top_k: [],
              ...(tileDanger ? { tile_danger: tileDanger, ...state } : {}),
            }));
          }
          const aid = isLive ? 4 : 0;
          const outcome = oaPtr
            ? Array.from(HEAPF32.subarray((oaPtr >> 2) + aid * 32, (oaPtr >> 2) + (aid + 1) * 32))
            : undefined;
          return writeStr(JSON.stringify({
            acted: true,
            frames_consumed: frames,
            chosen_action: aid,
            reply: isLive ? { type: "reach", actor: 0 } : { type: "dahai", actor: 0, pai: "1m", tsumogiri: false },
            top_k: [{
              action_id: aid,
              prob: isLive ? probs4 : HEAPF32[(probsPtr >> 2) + 0],
              logit: isLive ? logits4 : logits0,
              label: isLive ? "reach+dahai 1m (tedashi)" : "dahai 1m (tedashi)",
              mjai: isLive ? { type: "reach", actor: 0 } : { type: "dahai", actor: 0, pai: "1m", tsumogiri: false },
              ...(outcome ? { outcome } : {}),
            }],
            ...(tileDanger ? { tile_danger: tileDanger, ...state } : {}),
          }));
        },
        UTF8ToString: readStr,
        stringToUTF8: (s, outPtr) => {
          const enc = new TextEncoder().encode(s);
          HEAPU8.set(enc, outPtr);
          HEAPU8[outPtr + enc.byteLength] = 0;
        },
        lengthBytesUTF8: (s) => new TextEncoder().encode(s).byteLength,
      };
    }
  `;
  const wasmUrl = `data:text/javascript;base64,${Buffer.from(mockWasmSource, "utf-8").toString("base64")}`;

  let listener: ((msg: WorkerResponse) => void) | null = null;
  const ctrl = new MikiriWorkerController((resp) => listener?.(resp));
  const transport: WorkerTransport = {
    postMessage: (req: WorkerRequest) => { void ctrl.handle(req); },
    onMessage: (h) => { listener = h; },
    terminate: () => { ctrl.dispose(); },
  };

  const client = await Riichi4P.create({
    modelBytes: bytes4p,
    wasmUrl,
    seat: 0,
    ...selection,
    backend: "reference",
    transport,
  });

  const native = (globalThis as unknown as { __mikiriMockState: typeof selection & { probeLogitsObserved: { logits: number[] }[] } }).__mikiriMockState;
  assert.equal(native.bot, selection.bot);

  // 1. Probe BEFORE any feed (empty ring).
  const probeBefore = await client.probe({ type: "tsumo", actor: 0, pai: "1m" }, { withOutcome: true });
  assert.equal(probeBefore.acted, true);
  assert.deepEqual(probeBefore.reply, { type: "dahai", actor: 0, pai: "1m", tsumogiri: false });
  assert.equal(probeBefore.top_k[0].outcome?.length, 32);
  assert.equal(probeBefore.tile_danger?.probs.length, 37 * 3 * 7);
  assert.equal(probeBefore.value_probs?.length, 64);
  assert.ok(Math.abs(probeBefore.value_probs!.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  assert.ok(Math.abs(probeBefore.temperature! - 2 ** 0.7 / 512) < 1e-8);

  // 2. Feed acting frame with outcome: gets real executable MJAI reply + outcome + tile_danger.
  const feedAct = await client.feed(
    [{ type: "start_kyoku" }, { type: "tsumo", actor: 0, pai: "1m" }],
    { withOutcome: true },
  );
  assert.equal(feedAct.acted, true);
  assert.equal(feedAct.frames_consumed, 1);
  assert.deepEqual(feedAct.reply, { type: "reach", actor: 0 });
  assert.equal(feedAct.top_k[0].label, "reach+dahai 1m (tedashi)");
  assert.deepEqual(feedAct.top_k[0].mjai, { type: "reach", actor: 0 });
  assert.equal(feedAct.top_k[0].outcome?.length, 32);
  assert.equal(feedAct.tile_danger?.probs.length, 37 * 3 * 7);
  assert.equal(feedAct.value_probs?.length, 64);
  assert.ok(Math.abs(feedAct.value_probs!.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  assert.ok(Math.abs(feedAct.temperature! - 2 ** 0.7 / 512) < 1e-8);

  // 3. Server echoes viewer's reach -> cached dahai reply with ZERO extra forward frames!
  const feedReachEcho = await client.feed({ type: "reach", actor: 0 });
  assert.equal(feedReachEcho.acted, true);
  assert.equal(feedReachEcho.frames_consumed, 0);
  assert.deepEqual(feedReachEcho.reply, { type: "dahai", actor: 0, pai: "1m", tsumogiri: false });

  // 4. Non-acting frame with outcome still returns tile_danger!
  const feedNoop = await client.feed({ type: "dahai", actor: 1, pai: "9p" }, { withOutcome: true });
  assert.equal(feedNoop.acted, false);
  assert.equal(feedNoop.reply, null);
  assert.equal(feedNoop.tile_danger?.probs.length, 37 * 3 * 7);
  assert.equal(feedNoop.value_probs?.length, 64);
  assert.ok(Math.abs(feedNoop.value_probs!.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  assert.ok(Math.abs(feedNoop.temperature! - 2 ** 0.7 / 512) < 1e-8);

  // 5. Probe AFTER feeds must use the live advanced ring (different logit vs empty ring!) and remain read-only.
  const probeAfter1 = await client.probe({ type: "tsumo", actor: 0, pai: "1m" }, { withOutcome: true });
  const probeAfter2 = await client.probe({ type: "tsumo", actor: 0, pai: "1m" }, { withOutcome: true });
  const [before, after, replay] = native.probeLogitsObserved;
  assert.notDeepEqual(before.logits, after.logits);
  assert.deepEqual(after.logits, replay.logits);
  assert.equal(probeAfter1.top_k[0].logit, probeAfter2.top_k[0].logit);

  await client.close();
});

test("MikiriWorkerController serializes concurrent requests without interleaving state", async () => {
  const bytes4p = buildSyntheticMikiriPackage("riichi_4p", { withOutcome: false });
  const eventsSeen: string[] = [];
  let inFlight = 0;
  let maxConcurrent = 0;

  // Mock WebGPU device with an asynchronous mapAsync delay so concurrent feed/probe/reset requests
  // would overlap and corrupt ring.position if MikiriWorkerController did not serialize handle().
  const wgsl = readFileSync(WGSL_PATH, "utf-8");
  const mockDevice: GpuDeviceLike = {
    createShaderModule: () => ({}),
    createComputePipeline: (desc) => ({
      entryPoint: desc.compute.entryPoint,
      getBindGroupLayout: () => ({ entryPoint: desc.compute.entryPoint }),
    }) as unknown as { getBindGroupLayout(i: number): unknown },
    createBuffer: (desc) => {
      const backing = new ArrayBuffer(desc.size);
      return {
        size: desc.size,
        mapAsync: async () => {
          await new Promise((r) => setTimeout(r, 10));
        },
        getMappedRange: (off = 0, sz = desc.size) => backing.slice(off, off + sz),
        unmap: () => {},
        destroy: () => {},
      };
    },
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        dispatchWorkgroups: () => {},
        end: () => {},
      }),
      copyBufferToBuffer: () => {},
      finish: () => ({}),
    }),
    queue: { writeBuffer: () => {}, submit: () => {} },
    destroy: () => {},
  };

  const mockWasmSource = `
    export default async function createMockWasm() {
      const buf = new ArrayBuffer(2 * 1024 * 1024);
      const HEAPU8 = new Uint8Array(buf);
      const HEAP16 = new Int16Array(buf);
      const HEAP32 = new Int32Array(buf);
      const HEAPF32 = new Float32Array(buf);
      let nextPtr = 64;
      const alloc = (bytes) => { const p = (nextPtr + 7) & ~7; nextPtr = p + Math.max(8, bytes); return p; };
      const readStr = (ptr) => { let e = ptr; while (HEAPU8[e] !== 0) e++; return new TextDecoder().decode(HEAPU8.subarray(ptr, e)); };
      const writeStr = (s) => { const enc = new TextEncoder().encode(s); const p = alloc(enc.byteLength + 1); HEAPU8.set(enc, p); HEAPU8[p + enc.byteLength] = 0; return p; };
      return {
        HEAPU8, HEAP16, HEAP32, HEAPF32,
        _malloc: alloc, _free: () => {}, _mikiri_last_error: () => writeStr(""),
        _mikiri_model_load_bytes: () => 1, _mikiri_model_destroy: () => {},
        _mikiri_session_create_v2: () => 2, _mikiri_session_destroy: () => {},
        _mikiri_session_reset_hand: () => { globalThis.__mikiriOrder.push("reset"); },
        _mikiri_session_feed_json: () => 0, _mikiri_session_probe_json: () => 0,
        _mikiri_session_consume_pending_riichi_json: () => writeStr(""),
        _mikiri_session_apply_and_project: (_s, evPtr, cellsPtr, maskPtr, emitPtr, resetPtr) => {
          const ev = JSON.parse(readStr(evPtr));
          globalThis.__mikiriOrder.push("enter:" + ev.pai);
          globalThis.__mikiriInFlight.enter();
          HEAP32[resetPtr >> 2] = 0;
          HEAP32[emitPtr >> 2] = 1;
          HEAP16.fill(-1, cellsPtr >> 1, (cellsPtr >> 1) + 39 * 72);
          HEAPU8.fill(0, maskPtr, maskPtr + 684);
          HEAPU8[maskPtr + 0] = 1;
          return 0;
        },
        _mikiri_session_project_probe: () => 0,
        _mikiri_session_format_external_result_json: () => {
          globalThis.__mikiriInFlight.leave();
          globalThis.__mikiriOrder.push("exit");
          return writeStr(JSON.stringify({ acted: true, frames_consumed: 1, chosen_action: 0, reply: null, top_k: [] }));
        },
        UTF8ToString: readStr,
        stringToUTF8: (s, p) => { const enc = new TextEncoder().encode(s); HEAPU8.set(enc, p); HEAPU8[p + enc.byteLength] = 0; },
        lengthBytesUTF8: (s) => new TextEncoder().encode(s).byteLength,
      };
    }
  `;
  const wasmUrl = `data:text/javascript;base64,${Buffer.from(mockWasmSource, "utf-8").toString("base64")}`;

  (globalThis as unknown as Record<string, unknown>).__mikiriOrder = eventsSeen;
  (globalThis as unknown as Record<string, unknown>).__mikiriInFlight = {
    enter: () => { inFlight += 1; if (inFlight > maxConcurrent) maxConcurrent = inFlight; },
    leave: () => { inFlight -= 1; },
  };
  const origNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const origFetch = globalThis.fetch;
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { gpu: { requestAdapter: async () => ({ requestDevice: async () => mockDevice }) } },
  });
  globalThis.fetch = (async () => ({ ok: true, text: async () => wgsl })) as unknown as typeof fetch;

  try {
    let listener: ((msg: WorkerResponse) => void) | null = null;
    const ctrl = new MikiriWorkerController((resp) => listener?.(resp));
    const transport: WorkerTransport = {
      postMessage: (req: WorkerRequest) => { void ctrl.handle(req); },
      onMessage: (h) => { listener = h; },
      terminate: () => { ctrl.dispose(); },
    };
    const client = await Riichi4P.create({
      modelBytes: bytes4p,
      wasmUrl,
      wgslUrl: "https://mock.local/mikiri_v1.wgsl",
      seat: 0,
      ...selection,
      backend: "webgpu",
      transport,
    });
    // Fire two feeds and a reset concurrently without awaiting between them.
    await Promise.all([
      client.feed({ type: "tsumo", actor: 0, pai: "1m" }),
      client.feed({ type: "tsumo", actor: 0, pai: "2m" }),
      client.resetHand(),
    ]);
    assert.equal(maxConcurrent, 1, "Worker requests must execute strictly serially without overlap");
    assert.deepEqual(eventsSeen, ["enter:1m", "exit", "enter:2m", "exit", "reset"]);
    await client.close();
  } finally {
    if (origNav) Object.defineProperty(globalThis, "navigator", origNav);
    else delete (globalThis as { navigator?: unknown }).navigator;
    globalThis.fetch = origFetch;
  }
});

test("OPFS default cache key differentiates identical basenames across distinct URLs", async () => {
  const k1 = await defaultCacheKey("https://cdn.example.com/a/model.mikiri");
  const k2 = await defaultCacheKey("https://cdn.example.com/b/model.mikiri");
  assert.notEqual(k1, k2);

  // End-to-end mock OPFS + fetch test: loading /a/model.mikiri then /b/model.mikiri must return distinct bytes.
  const store = new Map<string, Uint8Array>();
  const mockDir = {
    getFileHandle: async (name: string, opts?: { create?: boolean }) => {
      if (!store.has(name) && !opts?.create) throw new Error("NotFoundError");
      return {
        getFile: async () => ({ arrayBuffer: async () => store.get(name)!.buffer.slice(0) }),
        createWritable: async () => {
          let written = new Uint8Array(0);
          return {
            write: async (data: Uint8Array) => { written = new Uint8Array(data); },
            close: async () => { store.set(name, written); },
          };
        },
      };
    },
  };
  const mockRoot = { getDirectoryHandle: async () => mockDir };
  const payloadA = new Uint8Array(32).fill(0x11);
  const payloadB = new Uint8Array(32).fill(0x22);
  let fetchCount = 0;

  const origNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const origFetch = globalThis.fetch;
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { storage: { getDirectory: async () => mockRoot } },
  });
  globalThis.fetch = (async (url: string) => {
    fetchCount += 1;
    const data = url.includes("/a/") ? payloadA : payloadB;
    return { ok: true, status: 200, headers: new Headers(), body: null, arrayBuffer: async () => data.buffer.slice(0) };
  }) as unknown as typeof fetch;

  try {
    const gotA1 = await loadModelBytesWithCache({ url: "https://cdn.example.com/a/model.mikiri" });
    const gotB1 = await loadModelBytesWithCache({ url: "https://cdn.example.com/b/model.mikiri" });
    const gotA2 = await loadModelBytesWithCache({ url: "https://cdn.example.com/a/model.mikiri" });
    assert.deepEqual(gotA1, payloadA);
    assert.deepEqual(gotB1, payloadB);
    assert.deepEqual(gotA2, payloadA);
    assert.equal(fetchCount, 2, "Second fetch of /a/model.mikiri should hit OPFS cache while /b/model.mikiri misses");
  } finally {
    if (origNav) Object.defineProperty(globalThis, "navigator", origNav);
    else delete (globalThis as { navigator?: unknown }).navigator;
    globalThis.fetch = origFetch;
  }
});

test("Riichi4P / Riichi3P Worker RPC enforces game contract and options", async () => {
  const bytes4p = buildSyntheticMikiriPackage("riichi_4p");
  const bytes3p = buildSyntheticMikiriPackage("riichi_3p");
  assert.equal((await sha256Hex(bytes4p)).length, 64);

  const makeInMemoryTransport = (): WorkerTransport => {
    let listener: ((msg: WorkerResponse) => void) | null = null;
    const ctrl = new MikiriWorkerController((resp) => listener?.(resp));
    return {
      postMessage: (req: WorkerRequest) => { void ctrl.handle(req); },
      onMessage: (h) => { listener = h; },
      terminate: () => { ctrl.dispose(); },
    };
  };

  // Untyped JavaScript callers must supply the bot id too.
  for (const field of ["bot"] as const) {
    const incomplete = { ...selection };
    Reflect.deleteProperty(incomplete, field);
    await assert.rejects(
      () => Riichi4P.create({
        modelBytes: bytes4p,
        seat: 0,
        ...incomplete,
        backend: "reference",
        transport: makeInMemoryTransport(),
      }),
      new RegExp(field),
    );
  }

  const client4p = await Riichi4P.create({
    modelBytes: bytes4p,
    seat: 0,
    ...selection,
    backend: "reference",
    transport: makeInMemoryTransport(),
  });
  assert.equal(client4p.backend, "reference");
  assert.equal(client4p.manifest.game, "riichi_4p");
  await client4p.resetHand();
  await client4p.close();

  // Riichi3P must reject a 4P package cleanly.
  await assert.rejects(
    () =>
      Riichi3P.create({
        modelBytes: bytes4p,
        seat: 0,
        ...selection,
        backend: "reference",
        transport: makeInMemoryTransport(),
      }),
    /riichi_3p/,
  );

  const client3p = await Riichi3P.create({
    modelBytes: bytes3p,
    seat: 0,
    ...selection,
    backend: "reference",
    transport: makeInMemoryTransport(),
  });
  assert.equal(client3p.manifest.game, "riichi_3p");
  await client3p.close();

  // Failed init must terminate the transport so leaked workers do not accumulate.
  let terminatedOnError = false;
  let errListener: ((msg: WorkerResponse) => void) | null = null;
  const errCtrl = new MikiriWorkerController((resp) => errListener?.(resp));
  const errTransport: WorkerTransport = {
    postMessage: (req: WorkerRequest) => { void errCtrl.handle(req); },
    onMessage: (h) => { errListener = h; },
    terminate: () => { terminatedOnError = true; errCtrl.dispose(); },
  };
  await assert.rejects(
    () =>
      Riichi4P.create({
        modelBytes: new Uint8Array([1, 2, 3]),
        seat: 0,
        ...selection,
        backend: "reference",
        transport: errTransport,
      }),
    /truncated/,
  );
  assert.equal(terminatedOnError, true, "Failed create() must terminate worker transport");

  // Uncaught worker load/script error must reject create() immediately and terminate the worker instead of hanging.
  let terminatedOnWorkerError = false;
  let errorHandler: ((err: Error) => void) | null = null;
  const workerErrTransport: WorkerTransport = {
    postMessage: () => {
      queueMicrotask(() => errorHandler?.(new Error("mikiri: worker error: failed to load worker script")));
    },
    onMessage: () => {},
    onError: (h) => { errorHandler = h; },
    terminate: () => { terminatedOnWorkerError = true; },
  };
  await assert.rejects(
    () =>
      Riichi4P.create({
        modelBytes: bytes4p,
        seat: 0,
        ...selection,
        backend: "reference",
        transport: workerErrTransport,
      }),
    /worker error/,
  );
  assert.equal(terminatedOnWorkerError, true, "Worker load error must terminate transport");
});

test("Automatic backend falls back to WASM when WebGPU device initialization fails", async () => {
  const bytes4p = buildSyntheticMikiriPackage("riichi_4p", { withOutcome: false });
  const mockWasmSource = `
    export default async function createMockWasm() {
      const buf = new ArrayBuffer(2 * 1024 * 1024);
      const HEAPU8 = new Uint8Array(buf);
      const HEAP16 = new Int16Array(buf);
      const HEAP32 = new Int32Array(buf);
      const HEAPF32 = new Float32Array(buf);
      let nextPtr = 64;
      const alloc = (bytes) => { const p = (nextPtr + 7) & ~7; nextPtr = p + Math.max(8, bytes); return p; };
      const readStr = (ptr) => { let e = ptr; while (HEAPU8[e] !== 0) e++; return new TextDecoder().decode(HEAPU8.subarray(ptr, e)); };
      const writeStr = (s) => { const enc = new TextEncoder().encode(s); const p = alloc(enc.byteLength + 1); HEAPU8.set(enc, p); HEAPU8[p + enc.byteLength] = 0; return p; };
      return {
        HEAPU8, HEAP16, HEAP32, HEAPF32,
        _malloc: alloc, _free: () => {}, _mikiri_last_error: () => writeStr(""),
        _mikiri_model_load_bytes: () => 1, _mikiri_model_destroy: () => {},
        _mikiri_session_create_v2: () => 2, _mikiri_session_destroy: () => {},
        _mikiri_session_reset_hand: () => {},
        _mikiri_session_feed_json: () => writeStr(JSON.stringify({ acted: false, frames_consumed: 0, chosen_action: -1, reply: null, top_k: [] })),
        _mikiri_session_probe_json: () => writeStr(JSON.stringify({ acted: false, frames_consumed: 0, chosen_action: -1, reply: null, top_k: [] })),
        _mikiri_session_apply_and_project: () => 0,
        _mikiri_session_consume_pending_riichi_json: () => writeStr(""),
        _mikiri_session_project_probe: () => 0,
        _mikiri_session_format_external_result_json: () => writeStr("{}"),
        UTF8ToString: readStr,
        stringToUTF8: (s, p) => { const enc = new TextEncoder().encode(s); HEAPU8.set(enc, p); HEAPU8[p + enc.byteLength] = 0; },
        lengthBytesUTF8: (s) => new TextEncoder().encode(s).byteLength,
      };
    }
  `;
  const wasmUrl = `data:text/javascript;base64,${Buffer.from(mockWasmSource, "utf-8").toString("base64")}`;

  const origNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const origFetch = globalThis.fetch;
  // Adapter succeeds (so isSupported() === true), but device acquisition fails.
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      gpu: {
        requestAdapter: async () => ({
          requestDevice: async () => {
            throw new Error("simulated GPUDevice failure");
          },
        }),
      },
    },
  });
  globalThis.fetch = (async () => ({ ok: true, text: async () => "" })) as unknown as typeof fetch;

  const makeTransport = (): WorkerTransport => {
    let listener: ((msg: WorkerResponse) => void) | null = null;
    const ctrl = new MikiriWorkerController((resp) => listener?.(resp));
    return {
      postMessage: (req: WorkerRequest) => { void ctrl.handle(req); },
      onMessage: (h) => { listener = h; },
      terminate: () => { ctrl.dispose(); },
    };
  };

  try {
    // 1. backend: "auto" falls back cleanly to the already-initialized WASM session.
    const clientAuto = await Riichi4P.create({
      modelBytes: bytes4p,
      wasmUrl,
      wgslUrl: "https://mock.local/mikiri_v1.wgsl",
      seat: 0,
      ...selection,
      backend: "auto",
      transport: makeTransport(),
    });
    assert.equal(clientAuto.backend, "wasm");
    const res = await clientAuto.feed({ type: "start_game" });
    assert.equal(res.acted, false);
    await clientAuto.close();

    // 2. Explicit backend: "webgpu" still surfaces the failure instead of silently downgrading.
    await assert.rejects(
      () =>
        Riichi4P.create({
          modelBytes: bytes4p,
          wasmUrl,
          wgslUrl: "https://mock.local/mikiri_v1.wgsl",
          seat: 0,
          ...selection,
          backend: "webgpu",
          transport: makeTransport(),
        }),
      /simulated GPUDevice failure/,
    );
  } finally {
    if (origNav) Object.defineProperty(globalThis, "navigator", origNav);
    else delete (globalThis as { navigator?: unknown }).navigator;
    globalThis.fetch = origFetch;
  }
});
