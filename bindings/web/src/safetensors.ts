/**
 * Zero-dependency Safetensors-framed `.mikiri` (`mikiri_v1`) parser & validator.
 *
 * Parses the exact same 64-byte-aligned binary package consumed by C++17 native
 * servers, WASM SIMD128, and WebGPU WGSL backends.
 */

export type MatrixDType = "bf16" | "fp32";
export type TensorDType = "BF16" | "F32";

export interface ActorManifest {
  layers: number;
  width: number;
  temporal_heads: number;
  temporal_kv_heads: number;
  temporal_head_dim: number;
  spatial_heads: number;
  spatial_head_dim: number;
  ffn_width: number;
  window: number;
  keys: number;
  tile_keys: number;
  slots: number;
  cell_vocab: number;
  tile_families: number;
  global_actions: number;
  actions: number;
  rms_eps: number;
  rope_base: number;
}

export interface RiichiManifest {
  players: number;
  tile_types: number[];
  red_tile_rows: number[];
  physical_tiles: number;
  has_chi: boolean;
  has_kita: boolean;
  reward_fields: number;
}

export interface OutcomeManifest {
  width: number;
  ffn_width: number;
  ffn_kind: "swiglu" | "relu2";
  qk_norm: boolean;
  ending_classes: number;
  opponents: number;
  tile_danger_classes: number;
  value_bins: number;
  value_support: [number, number];
  temperature_unit: number;
  temperature_outputs: 1;
}

export interface MikiriManifest {
  schema: "mikiri_v1";
  release: string;
  game: "riichi_4p" | "riichi_3p" | string;
  encoding: "riichi-4p-2612" | "riichi-3p-2612" | string;
  matrix_dtype: MatrixDType;
  actor: ActorManifest;
  riichi: RiichiManifest;
  outcome: OutcomeManifest | null;
  source_sha256?: string | null;
}

export interface TensorRecord {
  name: string;
  dtype: TensorDType;
  shape: number[];
  byteOffset: number;
  byteLength: number;
  bytes: Uint8Array;
}

export interface ParsedMikiriPackage {
  manifest: MikiriManifest;
  tensors: Map<string, TensorRecord>;
  dataStart: number;
  totalBytes: number;
}

function isPositiveInt(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v > 0;
}

function isFinitePositive(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v) && v > 0;
}

function dtypeBytes(dtype: TensorDType): number {
  return dtype === "F32" ? 4 : 2;
}

/**
 * Exact IEEE-754 BF16 -> FP32 bit-shift unpack (`u16 << 16 -> f32`), matching
 * C++17 `bf16_to_f32_scalar`, WASM SIMD128 `i32x4.shl(..., 16)`, and WGSL
 * `bitcast<f32>(u32(w) << 16u)`.
 */
export function unpackBf16ToF32(bytes: Uint8Array): Float32Array {
  if ((bytes.byteLength & 1) !== 0) {
    throw new Error(`BF16 buffer byteLength must be even, got ${bytes.byteLength}`);
  }
  const n = bytes.byteLength >>> 1;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const outU32 = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    outU32[i] = view.getUint16(i << 1, true) << 16;
  }
  return new Float32Array(outU32.buffer);
}

/**
 * Packs a BF16 byte slice into a 4-byte-aligned `Uint32Array` for WebGPU
 * `array<u32>` storage buffer uploads (zero-padding final odd element if any).
 */
export function packBf16AsU32(bytes: Uint8Array): Uint32Array {
  if ((bytes.byteLength & 1) !== 0) {
    throw new Error(`BF16 buffer byteLength must be even, got ${bytes.byteLength}`);
  }
  const words = (bytes.byteLength + 3) >>> 2;
  const padded = new Uint8Array(words * 4);
  padded.set(bytes);
  return new Uint32Array(padded.buffer);
}

/**
 * Decodes any `TensorRecord` (`F32` or `BF16`) into a freshly owned `Float32Array`.
 */
export function decodeTensorF32(rec: TensorRecord): Float32Array {
  if (rec.dtype === "BF16") {
    return unpackBf16ToF32(rec.bytes);
  }
  const n = rec.byteLength >>> 2;
  const view = new DataView(rec.bytes.buffer, rec.bytes.byteOffset, rec.bytes.byteLength);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = view.getFloat32(i << 2, true);
  }
  return out;
}

function requireTensor(
  tensors: Map<string, TensorRecord>,
  name: string,
  expectedDType: TensorDType,
  expectedShape: number[],
): TensorRecord {
  const rec = tensors.get(name);
  if (!rec) {
    throw new Error(`mikiri_v1: missing required tensor '${name}'`);
  }
  if (rec.dtype !== expectedDType) {
    throw new Error(`mikiri_v1: tensor '${name}' has dtype '${rec.dtype}', expected '${expectedDType}'`);
  }
  if (
    rec.shape.length !== expectedShape.length ||
    rec.shape.some((d, idx) => d !== expectedShape[idx])
  ) {
    throw new Error(
      `mikiri_v1: tensor '${name}' has shape [${rec.shape.join(",")}], expected [${expectedShape.join(",")}]`,
    );
  }
  return rec;
}

function validateManifestAndTensors(manifest: MikiriManifest, tensors: Map<string, TensorRecord>): void {
  if (manifest.schema !== "mikiri_v1") {
    throw new Error(`mikiri_v1: unsupported schema '${String(manifest.schema)}'`);
  }
  if (manifest.matrix_dtype !== "bf16" && manifest.matrix_dtype !== "fp32") {
    throw new Error(`mikiri_v1: unsupported matrix_dtype '${String(manifest.matrix_dtype)}'`);
  }
  const a = manifest.actor;
  if (
    !a ||
    !isPositiveInt(a.layers) ||
    !isPositiveInt(a.width) ||
    a.width % 2 !== 0 ||
    !isPositiveInt(a.temporal_heads) ||
    !isPositiveInt(a.temporal_kv_heads) ||
    a.temporal_heads % a.temporal_kv_heads !== 0 ||
    !isPositiveInt(a.temporal_head_dim) ||
    a.temporal_head_dim % 2 !== 0 ||
    !isPositiveInt(a.spatial_heads) ||
    !isPositiveInt(a.spatial_head_dim) ||
    !isPositiveInt(a.ffn_width) ||
    !isPositiveInt(a.window) ||
    !isPositiveInt(a.keys) ||
    !isPositiveInt(a.tile_keys) ||
    a.tile_keys >= a.keys ||
    !isPositiveInt(a.slots) ||
    !isPositiveInt(a.cell_vocab) ||
    !isPositiveInt(a.tile_families) ||
    !isPositiveInt(a.global_actions) ||
    !isFinitePositive(a.rms_eps) ||
    !isFinitePositive(a.rope_base) ||
    a.tile_keys * a.tile_families + a.global_actions !== a.actions
  ) {
    throw new Error("mikiri_v1: invalid actor geometry in manifest");
  }

  const r = manifest.riichi;
  if (
    !r ||
    !Number.isInteger(r.players) ||
    r.players < 2 ||
    !Array.isArray(r.tile_types) ||
    !Array.isArray(r.red_tile_rows) ||
    r.tile_types.length !== a.tile_keys ||
    r.tile_types.length + r.red_tile_rows.length !== r.physical_tiles
  ) {
    throw new Error("mikiri_v1: inconsistent riichi tile layout in manifest");
  }
  for (const row of r.red_tile_rows) {
    if (!Number.isInteger(row) || row < 0 || row >= a.tile_keys) {
      throw new Error(`mikiri_v1: red_tile_rows index ${String(row)} out of range [0, ${a.tile_keys})`);
    }
  }
  const is4p = manifest.game === "riichi_4p" && manifest.encoding === "riichi-4p-2612";
  const is3p = manifest.game === "riichi_3p" && manifest.encoding === "riichi-3p-2612";
  if (!is4p && !is3p) {
    throw new Error(`mikiri_v1: unsupported game/encoding profile '${manifest.game}' / '${manifest.encoding}'`);
  }
  const expPlayers = is3p ? 3 : 4;
  const expKeys = is3p ? 31 : 39;
  const expTileKeys = is3p ? 27 : 34;
  const expSlots = is3p ? 60 : 72;
  const expCellVocab = is3p ? 1265 : 1451;
  const expTileFamilies = is3p ? 15 : 20;
  const expGlobalActions = 4;
  const expActions = expTileKeys * expTileFamilies + expGlobalActions;
  const expPhysicalTiles = is3p ? 29 : 37;
  const expRedRows = is3p ? [6, 15] : [4, 13, 22];
  const redRowsMatch =
    r.red_tile_rows.length === expRedRows.length && r.red_tile_rows.every((v, idx) => v === expRedRows[idx]);
  if (
    r.players !== expPlayers ||
    a.keys !== expKeys ||
    a.tile_keys !== expTileKeys ||
    a.slots !== expSlots ||
    a.cell_vocab !== expCellVocab ||
    a.tile_families !== expTileFamilies ||
    a.global_actions !== expGlobalActions ||
    a.actions !== expActions ||
    r.physical_tiles !== expPhysicalTiles ||
    !redRowsMatch ||
    r.has_chi !== !is3p ||
    r.has_kita !== is3p ||
    r.reward_fields !== expPlayers
  ) {
    throw new Error(`mikiri_v1: manifest geometry does not match fixed ${manifest.encoding} profile`);
  }

  const md: TensorDType = manifest.matrix_dtype === "bf16" ? "BF16" : "F32";
  const tq = a.temporal_heads * a.temporal_head_dim;
  const tkv = a.temporal_kv_heads * a.temporal_head_dim;
  const sd = a.spatial_heads * a.spatial_head_dim;

  requireTensor(tensors, "actor.embed.cell", "F32", [a.cell_vocab, a.width]);
  requireTensor(tensors, "actor.embed.key", "F32", [a.keys, a.width]);
  for (let i = 0; i < a.layers; i++) {
    const p = `actor.blocks.${i}.`;
    requireTensor(tensors, `${p}pre_spatial.qkv.weight`, md, [3 * sd, a.width]);
    requireTensor(tensors, `${p}pre_spatial.output.weight`, md, [a.width, sd]);
    requireTensor(tensors, `${p}pre_spatial.q_norm`, "F32", [a.spatial_head_dim]);
    requireTensor(tensors, `${p}pre_spatial.k_norm`, "F32", [a.spatial_head_dim]);
    requireTensor(tensors, `${p}pre_ffn.up.weight`, md, [a.ffn_width, a.width]);
    requireTensor(tensors, `${p}pre_ffn.down.weight`, md, [a.width, a.ffn_width]);
    requireTensor(tensors, `${p}temporal.qkv.weight`, md, [tq + 2 * tkv, a.width]);
    requireTensor(tensors, `${p}temporal.output.weight`, md, [a.width, tq]);
    requireTensor(tensors, `${p}temporal.q_norm`, "F32", [a.temporal_head_dim]);
    requireTensor(tensors, `${p}temporal.k_norm`, "F32", [a.temporal_head_dim]);
    requireTensor(tensors, `${p}mid_ffn.up.weight`, md, [a.ffn_width, a.width]);
    requireTensor(tensors, `${p}mid_ffn.down.weight`, md, [a.width, a.ffn_width]);
    requireTensor(tensors, `${p}post_spatial.qkv.weight`, md, [3 * sd, a.width]);
    requireTensor(tensors, `${p}post_spatial.output.weight`, md, [a.width, sd]);
    requireTensor(tensors, `${p}post_spatial.q_norm`, "F32", [a.spatial_head_dim]);
    requireTensor(tensors, `${p}post_spatial.k_norm`, "F32", [a.spatial_head_dim]);
    requireTensor(tensors, `${p}post_ffn.up.weight`, md, [a.ffn_width, a.width]);
    requireTensor(tensors, `${p}post_ffn.down.weight`, md, [a.width, a.ffn_width]);
  }
  requireTensor(tensors, "actor.output_norm", "F32", [a.width]);
  requireTensor(tensors, "actor.readout.tile.weight", md, [a.tile_families, a.width]);
  requireTensor(tensors, "actor.readout.tile.bias", "F32", [a.tile_families]);
  requireTensor(tensors, "actor.readout.global.weight", md, [a.global_actions, a.width]);
  requireTensor(tensors, "actor.readout.global.bias", "F32", [a.global_actions]);

  if (manifest.outcome !== null) {
    const o = manifest.outcome;
    if (
      !isPositiveInt(o.width) ||
      o.width % 2 !== 0 ||
      !isPositiveInt(o.ffn_width) ||
      (o.ffn_kind !== "swiglu" && o.ffn_kind !== "relu2") ||
      !isPositiveInt(o.ending_classes) ||
      o.opponents !== r.players - 1 ||
      !isPositiveInt(o.value_bins) || o.value_bins < 2 ||
      !Array.isArray(o.value_support) || o.value_support.length !== 2 ||
      !o.value_support.every(Number.isFinite) || o.value_support[0] >= o.value_support[1] ||
      !Number.isFinite(o.temperature_unit) || o.temperature_unit <= 0 || o.temperature_outputs !== 1 ||
      !isPositiveInt(o.tile_danger_classes)
    ) {
      throw new Error("mikiri_v1: invalid outcome decoder manifest");
    }
    requireTensor(tensors, "outcome.embed.cell", "F32", [a.cell_vocab, o.width]);
    requireTensor(tensors, "outcome.embed.key", "F32", [a.keys, o.width]);
    for (let i = 0; i < a.layers; i++) {
      const p = `outcome.blocks.${i}.`;
      requireTensor(tensors, `${p}temporal.query.weight`, md, [tq, o.width]);
      requireTensor(tensors, `${p}temporal.output.weight`, md, [o.width, tq]);
      requireTensor(tensors, `${p}spatial.query.weight`, md, [sd, o.width]);
      requireTensor(tensors, `${p}spatial.output.weight`, md, [o.width, sd]);
      if (o.qk_norm) {
        requireTensor(tensors, `${p}temporal.q_norm`, "F32", [a.temporal_head_dim]);
        requireTensor(tensors, `${p}spatial.q_norm`, "F32", [a.spatial_head_dim]);
      }
      if (o.ffn_kind === "swiglu") {
        requireTensor(tensors, `${p}ffn.gate_value.weight`, md, [2 * o.ffn_width, o.width]);
        requireTensor(tensors, `${p}ffn.output.weight`, md, [o.width, o.ffn_width]);
      } else {
        requireTensor(tensors, `${p}ffn.up.weight`, md, [o.ffn_width, o.width]);
        requireTensor(tensors, `${p}ffn.down.weight`, md, [o.width, o.ffn_width]);
      }
    }
    requireTensor(tensors, "outcome.output_norm", "F32", [o.width]);
    requireTensor(tensors, "outcome.readout.tile.weight", md, [a.tile_families * o.ending_classes, o.width]);
    requireTensor(tensors, "outcome.readout.tile.bias", "F32", [a.tile_families * o.ending_classes]);
    requireTensor(tensors, "outcome.readout.global.weight", md, [a.global_actions * o.ending_classes, o.width]);
    requireTensor(tensors, "outcome.readout.global.bias", "F32", [a.global_actions * o.ending_classes]);
    requireTensor(tensors, "outcome.value.weight", md, [o.value_bins, o.width]);
    requireTensor(tensors, "outcome.value.bias", "F32", [o.value_bins]);
    requireTensor(tensors, "outcome.temperature.weight", md, [1, o.width]);
    requireTensor(tensors, "outcome.temperature.bias", "F32", [1]);
    const ot = o.opponents * o.tile_danger_classes;
    requireTensor(tensors, "outcome.tile_danger.weight", md, [2 * ot, o.width]);
    requireTensor(tensors, "outcome.tile_danger.bias", "F32", [2 * ot]);
  }
}

/**
 * Parses and strictly validates a `.mikiri` Safetensors `ArrayBuffer`.
 */
export function parseMikiriPackage(buffer: ArrayBuffer | Uint8Array): ParsedMikiriPackage {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength < 8) {
    throw new Error("mikiri_v1: truncated file (fewer than 8 bytes)");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLenBig = view.getBigUint64(0, true);
  if (headerLenBig > BigInt(bytes.byteLength - 8)) {
    throw new Error("mikiri_v1: safetensors header length exceeds payload bounds");
  }
  const headerLen = Number(headerLenBig);
  const dataStart = 8 + headerLen;
  const payloadSize = bytes.byteLength - dataStart;

  const headerText = new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(8, dataStart));
  const rawHeader = JSON.parse(headerText) as Record<string, unknown>;
  const meta = rawHeader.__metadata__ as Record<string, unknown> | undefined;
  if (!meta || typeof meta.mikiri !== "string") {
    throw new Error("mikiri_v1: missing __metadata__.mikiri contract");
  }
  const manifest = JSON.parse(meta.mikiri) as MikiriManifest;

  const tensors = new Map<string, TensorRecord>();
  for (const [name, entryRaw] of Object.entries(rawHeader)) {
    if (name === "__metadata__") continue;
    const entry = entryRaw as { dtype: string; shape: number[]; data_offsets: [number, number] };
    if (entry.dtype !== "F32" && entry.dtype !== "BF16") {
      throw new Error(`mikiri_v1: unsupported tensor dtype '${entry.dtype}' for '${name}'`);
    }
    if (!Array.isArray(entry.shape) || !Array.isArray(entry.data_offsets) || entry.data_offsets.length !== 2) {
      throw new Error(`mikiri_v1: malformed tensor header entry for '${name}'`);
    }
    let numel = 1;
    for (const d of entry.shape) {
      if (!Number.isInteger(d) || d < 0) {
        throw new Error(`mikiri_v1: negative or non-integer dimension in '${name}'`);
      }
      numel *= d;
    }
    const [begin, end] = entry.data_offsets;
    if (!Number.isInteger(begin) || !Number.isInteger(end) || begin < 0 || end < begin || end > payloadSize) {
      throw new Error(`mikiri_v1: data_offsets out of bounds for '${name}'`);
    }
    const expectedBytes = numel * dtypeBytes(entry.dtype);
    if (end - begin !== expectedBytes) {
      throw new Error(`mikiri_v1: byte length mismatch for '${name}' (${end - begin} != ${expectedBytes})`);
    }
    tensors.set(name, {
      name,
      dtype: entry.dtype,
      shape: entry.shape.slice(),
      byteOffset: dataStart + begin,
      byteLength: expectedBytes,
      bytes: bytes.subarray(dataStart + begin, dataStart + end),
    });
  }

  validateManifestAndTensors(manifest, tensors);
  return { manifest, tensors, dataStart, totalBytes: bytes.byteLength };
}
