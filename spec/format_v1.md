# Mikiri Format v1 Specification (`mikiri_v1`)

`mikiri_v1` is the public, self-contained model weight and contract format for
**Mikiri** inference packages for four-player and three-player Riichi.

The format is shared identically across:
- **Native CPU inference** (C++17, shared immutable model)
- **Browser client-side inference** (WASM SIMD128 + WebGPU WGSL, OPFS cached)
- **Standalone CLI** (standard MJAI stdin/stdout)

The release string labels the package. The game and encoding identify its profile.

The engine selects the observation profile from its own configuration using
the bot ID and table size. The input rotation is internal to the engine.

---

## 1. Container Framing

Every `.mikiri` (or `.safetensors`) file uses standard **Safetensors binary
framing**.

1. Bytes `[0, 8)`: little-endian `uint64` header length `H`.
2. Bytes `[8, 8 + H)`: UTF-8 JSON object containing:
   - `"__metadata__"`: `{"mikiri": "<canonical JSON string of MikiriManifest>"}`
   - One entry per tensor: `{"dtype": "BF16" | "F32", "shape": [...], "data_offsets": [begin, end]}`.
3. Bytes `[8 + H, EOF)`: contiguous raw little-endian tensor buffers.

### Alignment Guarantee

Pad the JSON header with spaces so that `8 + H` is a multiple of 64 bytes.
Store tensor data contiguously. Placing tensors whose sizes are multiples of
64 bytes first keeps those tensors aligned without gaps. Readers validate that
`begin <= end`, `end - begin == numel * element_bytes`, and all tensors lie
within file bounds.

---

## 2. Public Manifest Schema (`__metadata__.mikiri`)

```json
{
  "schema": "mikiri_v1",
  "release": "example",
  "game": "riichi_4p",
  "encoding": "riichi-4p-2612",
  "matrix_dtype": "bf16",
  "actor": {
    "layers": 6,
    "width": 512,
    "temporal_heads": 6,
    "temporal_kv_heads": 2,
    "temporal_head_dim": 64,
    "spatial_heads": 8,
    "spatial_head_dim": 64,
    "ffn_width": 1536,
    "window": 64,
    "keys": 39,
    "tile_keys": 34,
    "slots": 72,
    "cell_vocab": 1451,
    "tile_families": 20,
    "global_actions": 4,
    "actions": 684,
    "rms_eps": 1e-6,
    "rope_base": 10000.0
  },
  "riichi": {
    "players": 4,
    "tile_types": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33],
    "red_tile_rows": [4, 13, 22],
    "physical_tiles": 37,
    "has_chi": true,
    "has_kita": false,
    "reward_fields": 4
  },
  "outcome": null,
  "source_sha256": "<hex>"
}
```

### Supported `game` / `encoding` Profiles

| `game` | `encoding` | `players` | `keys` | `tile_keys` | `slots` | `cell_vocab` | `tile_families` | `actions` | `red_tile_rows` | `physical_tiles` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `riichi_4p` | `riichi-4p-2612` | 4 | 39 | 34 | 72 | 1451 | 20 | 684 | `[4, 13, 22]` | 37 |
| `riichi_3p` | `riichi-3p-2612` | 3 | 31 | 27 | 60 | 1265 | 15 | 409 | `[6, 15]` | 29 |

### Optional `outcome` Section

When an outcome decoder is bundled in the same file, `"outcome"` is an object
(instead of `null`):

```json
{
  "width": 256,
  "ffn_width": 768,
  "ffn_kind": "swiglu",
  "qk_norm": false,
  "ending_classes": 32,
  "opponents": 3,
  "tile_danger_classes": 7,
  "value_bins": 64,
  "value_support": [-6.0, 9.0],
  "temperature_outputs": 1,
  "temperature_unit": 0.001953125
}
```

Every package with a decoder includes all four heads. The final normalized
register row feeds both state projections, even when the viewer is idle.
Softmax over the value logits gives `value_probs` on equally spaced bins
between the two inclusive support endpoints. Their weighted mean predicts
the viewer’s final reward. The single raw temperature output gives
`temperature = temperature_unit * exp(raw)` in reward units per nat.

- `ffn_kind`: `"swiglu"` (`gate, value = split(linear(x))`, `silu(gate) * value`)
  or `"relu2"` (`relu(up(x))^2`).
- `qk_norm`: whether the decoder's temporal/spatial query projections apply
  per-head RMSNorm (`q_norm`) before attention.

---

## 3. Tensor Contract

Let:
- `D = actor.width`
- `L = actor.layers`
- `T_q = actor.temporal_heads * actor.temporal_head_dim`
- `T_kv = actor.temporal_kv_heads * actor.temporal_head_dim`
- `S_d = actor.spatial_heads * actor.spatial_head_dim`
- `F_a = actor.ffn_width`
- `M_dtype = "BF16"` when `matrix_dtype == "bf16"` (production default), or `"F32"` when `matrix_dtype == "fp32"` (diagnostic parity mode).

All pre-block RMSNorm gains are **folded offline** into the immediately
following projection matrix. All actor bilinear candidate embeddings and
diagonal bilinear form weights are **folded offline** into `actor.readout.tile.weight`.

### 3.1 Actor Tensors (Required)

| Tensor Name | Dtype | Shape | Notes |
|---|---|---|---|
| `actor.embed.cell` | `F32` | `[cell_vocab, D]` | Token field embedding table (`id == -1` contributes 0) |
| `actor.embed.key` | `F32` | `[keys, D]` | Per-key static identity bias |
| `actor.blocks.{i}.pre_spatial.qkv.weight` | `M_dtype` | `[3*S_d, D]` | Pre-folded with `pre_spatial_norm.weight` |
| `actor.blocks.{i}.pre_spatial.output.weight` | `M_dtype` | `[D, S_d]` | Bias-free |
| `actor.blocks.{i}.pre_spatial.q_norm` | `F32` | `[spatial_head_dim]` | Per-head RMSNorm gain |
| `actor.blocks.{i}.pre_spatial.k_norm` | `F32` | `[spatial_head_dim]` | Per-head RMSNorm gain |
| `actor.blocks.{i}.pre_ffn.up.weight` | `M_dtype` | `[F_a, D]` | Pre-folded with `pre_ffn_norm.weight`, bias-free |
| `actor.blocks.{i}.pre_ffn.down.weight` | `M_dtype` | `[D, F_a]` | Bias-free |
| `actor.blocks.{i}.temporal.qkv.weight` | `M_dtype` | `[T_q + 2*T_kv, D]` | Pre-folded with `temporal_norm.weight` |
| `actor.blocks.{i}.temporal.output.weight` | `M_dtype` | `[D, T_q]` | Bias-free |
| `actor.blocks.{i}.temporal.q_norm` | `F32` | `[temporal_head_dim]` | Per-head RMSNorm gain (applied before RoPE) |
| `actor.blocks.{i}.temporal.k_norm` | `F32` | `[temporal_head_dim]` | Per-head RMSNorm gain (applied before RoPE) |
| `actor.blocks.{i}.mid_ffn.up.weight` | `M_dtype` | `[F_a, D]` | Pre-folded with `mid_ffn_norm.weight`, bias-free |
| `actor.blocks.{i}.mid_ffn.down.weight` | `M_dtype` | `[D, F_a]` | Bias-free |
| `actor.blocks.{i}.post_spatial.qkv.weight` | `M_dtype` | `[3*S_d, D]` | Pre-folded with `post_spatial_norm.weight` (KV tapped by outcome decoder) |
| `actor.blocks.{i}.post_spatial.output.weight` | `M_dtype` | `[D, S_d]` | Bias-free |
| `actor.blocks.{i}.post_spatial.q_norm` | `F32` | `[spatial_head_dim]` | Per-head RMSNorm gain |
| `actor.blocks.{i}.post_spatial.k_norm` | `F32` | `[spatial_head_dim]` | Per-head RMSNorm gain |
| `actor.blocks.{i}.post_ffn.up.weight` | `M_dtype` | `[F_a, D]` | Pre-folded with `post_ffn_norm.weight`, bias-free |
| `actor.blocks.{i}.post_ffn.down.weight` | `M_dtype` | `[D, F_a]` | Bias-free |
| `actor.output_norm` | `F32` | `[D]` | Final RMSNorm gain |
| `actor.readout.tile.weight` | `M_dtype` | `[tile_families, D]` | Folded `(cand_rows * bilinear_w) / sqrt(D)` |
| `actor.readout.tile.bias` | `F32` | `[tile_families]` | Per-family bias |
| `actor.readout.global.weight` | `M_dtype` | `[global_actions, D]` | Direct readout on register row `keys - 1` |
| `actor.readout.global.bias` | `F32` | `[global_actions]` | Global action bias |

### 3.2 Outcome Decoder Tensors (Present iff `outcome != null`)

Let `D_o = outcome.width`, `F_o = outcome.ffn_width`, `C_e = outcome.ending_classes`,
`O_t = outcome.opponents * outcome.tile_danger_classes`.

| Tensor Name | Dtype | Shape | Notes |
|---|---|---|---|
| `outcome.embed.cell` | `F32` | `[cell_vocab, D_o]` | |
| `outcome.embed.key` | `F32` | `[keys, D_o]` | |
| `outcome.blocks.{i}.temporal.query.weight` | `M_dtype` | `[T_q, D_o]` | Pre-folded with temporal norm |
| `outcome.blocks.{i}.temporal.output.weight` | `M_dtype` | `[D_o, T_q]` | |
| `outcome.blocks.{i}.spatial.query.weight` | `M_dtype` | `[S_d, D_o]` | Pre-folded with spatial norm |
| `outcome.blocks.{i}.spatial.output.weight` | `M_dtype` | `[D_o, S_d]` | |
| `outcome.blocks.{i}.temporal.q_norm` | `F32` | `[temporal_head_dim]` | Only when `outcome.qk_norm == true` |
| `outcome.blocks.{i}.spatial.q_norm` | `F32` | `[spatial_head_dim]` | Only when `outcome.qk_norm == true` |
| `outcome.blocks.{i}.ffn.gate_value.weight` | `M_dtype` | `[2*F_o, D_o]` | When `ffn_kind == "swiglu"` (optional `.bias [2*F_o]`) |
| `outcome.blocks.{i}.ffn.output.weight` | `M_dtype` | `[D_o, F_o]` | When `ffn_kind == "swiglu"` (optional `.bias [D_o]`) |
| `outcome.blocks.{i}.ffn.up.weight` | `M_dtype` | `[F_o, D_o]` | When `ffn_kind == "relu2"` |
| `outcome.blocks.{i}.ffn.down.weight` | `M_dtype` | `[D_o, F_o]` | When `ffn_kind == "relu2"` |
| `outcome.output_norm` | `F32` | `[D_o]` | |
| `outcome.readout.tile.weight` | `M_dtype` | `[tile_families * C_e, D_o]` | Action-outcome head on tile rows `[0..tile_keys)` |
| `outcome.readout.tile.bias` | `F32` | `[tile_families * C_e]` | |
| `outcome.readout.global.weight` | `M_dtype` | `[global_actions * C_e, D_o]` | Action-outcome head on register row `keys - 1` |
| `outcome.readout.global.bias` | `F32` | `[global_actions * C_e]` | |
| `outcome.tile_danger.weight` | `M_dtype` | `[2 * O_t, D_o]` | Slot 0: ordinary `[0..tile_keys)`, Slot 1: `red_tile_rows` |
| `outcome.tile_danger.bias` | `F32` | `[2 * O_t]` | |
| `outcome.value.weight` | `M_dtype` | `[value_bins, D_o]` | |
| `outcome.value.bias` | `F32` | `[value_bins]` | |
| `outcome.temperature.weight` | `M_dtype` | `[1, D_o]` | |
| `outcome.temperature.bias` | `F32` | `[1]` | |

---

## 4. Exact Forward Semantics & Numerical Rules

1. **Input embedding & alpha rotation (FP32)**:
   - For each frame and key `k in [0, keys)`, sum `actor.embed.cell[id]` over all
     slots with `id >= 0` (`id == -1` is absent; any other out-of-range id is an
     error), then add `actor.embed.key[k]`.
   - Apply norm-preserving half-split rotation by `log(alpha)` with inverse
     frequencies `inv_freq[j] = 1 / rope_base^(j / (D/2))` for `j in [0, D/2)`:
     `(x_first * cos - x_second * sin, x_second * cos + x_first * sin)`.

2. **Symmetric 6-sublayer transformer block `i` (FP32 residuals and norms)**:
   - **RMSNorm (weightless, since gains are pre-folded)**:
     `rms(x) = x / sqrt(mean(x^2) + rms_eps)`.
   - **Pre-Spatial MHA (`pre_spatial`)**:
     - Project `qkv = linear(rms(x), pre_spatial.qkv.weight)` -> `Q, K_s, V_s [T, K, H_s, d_s]`.
     - Apply per-head FP32 RMSNorm with `pre_spatial.q_norm` / `pre_spatial.k_norm`.
     - Full attention over the `K` keys within each frame with scale `1 / sqrt(d_s)` and FP32 softmax.
     - Residual add: `x = x + linear(attended, pre_spatial.output.weight)`.
   - **Pre-FFN ReLU² (`pre_ffn`, FP32 activation square)**:
     - `h = max(0, linear_fp32(rms(x), pre_ffn.up.weight))`; `h = h * h`; `x = x + linear_fp32(h, pre_ffn.down.weight)`.
   - **Temporal GQA (`temporal`)**:
     - Project `qkv = linear(rms(x), temporal.qkv.weight)`.
     - Split into `Q [T, K, H_q, d]`, `K_new [T, K, H_kv, d]`, `V_new [T, K, H_kv, d]`.
     - Apply per-head FP32 RMSNorm with `temporal.q_norm` / `temporal.k_norm`.
     - Apply temporal RoPE at integer frame position `pos` with
       `inv_freq[j] = 1 / rope_base^(j / (d/2))`.
     - Round fresh temporal keys and values to the ring precision before
       attention and decoder taps. A BF16 ring uses round-to-nearest-even
       after key rotation. An FP32 ring keeps FP32 values. Queries stay FP32.
     - Append `(K_new, V_new)` conceptually to the sliding ring window of length
       `W` (storing at most `W - 1` prior steps in `RingHistory` per key and
       KV head); causal attention attends over `min(valid_len + t + 1, W)` steps
       with scale `1 / sqrt(d)` and FP32 softmax.
     - Residual add: `x = x + linear(attended, temporal.output.weight)`.
   - **Mid-FFN ReLU² (`mid_ffn`)**:
     - `h = max(0, linear_fp32(rms(x), mid_ffn.up.weight))`; `h = h * h`; `x = x + linear_fp32(h, mid_ffn.down.weight)`.
   - **Post-Spatial MHA (`post_spatial`, exposed to the optional outcome decoder)**:
     - Same Spatial MHA over `post_spatial.{qkv,q_norm,k_norm,output}`; its normalized `(K_s, V_s)` are tapped for the outcome decoder's spatial cross-attention.
   - **Post-FFN ReLU² (`post_ffn`)**:
     - `h = max(0, linear_fp32(rms(x), post_ffn.up.weight))`; `h = h * h`; `x = x + linear_fp32(h, post_ffn.down.weight)`.

3. **Actor readout (FP32 logits)**:
   - `y = rms(x) * actor.output_norm`
   - Tile action logits `[0, tile_keys * tile_families)`:
     `y[..., :tile_keys, :] @ actor.readout.tile.weight.T + actor.readout.tile.bias`,
     flattened in tile-major order (`tile * tile_families + family`).
   - Global action logits `[tile_keys * tile_families, actions)`:
     `y[..., keys - 1, :] @ actor.readout.global.weight.T + actor.readout.global.bias`.
   - Illegal actions are masked to `-1.0e30f` (or `-inf` prior to FP32 softmax).

4. **BF16 portability across hardware**:
   - The native kernels expand BF16 weights to FP32 and accumulate in FP32.
   - On WebGPU (WGSL) and WASM SIMD128: unpack each `uint16` BF16 weight via
     `bitcast<f32>(u32(w) << 16u)` / `i32x4.shl(..., 16)` directly into FP32
     registers and accumulate in FP32. Every backend reads the **exact same
     single BF16 file**.

5. **Ring KV Cache & Probe semantics**:
   - Logical ring layout per viewer: `[L, 2, K * H_kv, W - 1, d]` in the native model’s matrix dtype.
   - The session resets its ring at each `start_game` and `start_kyoku`.
   - A native probe overlays branch frames on top of a read-only parent ring
     without copying or mutating parent storage.

---

## 5. Action Vocabulary Order (`riichi-4p-2612` / `riichi-3p-2612`)

Tile-indexed families (`action_id = tile_row * tile_families + family`):

| Family | `riichi-4p-2612` (20) | `riichi-3p-2612` (15) |
|---:|---|---|
| 0 | `TEDASHI` | `TEDASHI` |
| 1 | `TEDASHI_RED` | `TEDASHI_RED` |
| 2 | `TSUMOGIRI` | `TSUMOGIRI` |
| 3 | `TSUMOGIRI_RED` | `TSUMOGIRI_RED` |
| 4 | `RIICHI_TEDASHI` | `RIICHI_TEDASHI` |
| 5 | `RIICHI_TEDASHI_RED` | `RIICHI_TEDASHI_RED` |
| 6 | `RIICHI_TSUMOGIRI` | `RIICHI_TSUMOGIRI` |
| 7 | `RIICHI_TSUMOGIRI_RED` | `RIICHI_TSUMOGIRI_RED` |
| 8 | `KAN` (ankan / kakan) | `KAN` (ankan / kakan) |
| 9 | `TSUMO` | `TSUMO` |
| 10 | `RON` | `RON` |
| 11 | `PON` | `PON` |
| 12 | `PON_RED` | `PON_RED` |
| 13 | `OPEN_KAN` | `OPEN_KAN` |
| 14 | `CHI_LOW` | `KITA` |
| 15 | `CHI_MIDDLE` | — |
| 16 | `CHI_HIGH` | — |
| 17 | `CHI_LOW_RED` | — |
| 18 | `CHI_MIDDLE_RED` | — |
| 19 | `CHI_HIGH_RED` | — |

Global actions (after `tile_keys * tile_families`):
- `+0`: `PASS`
- `+1`: `KYUUSHU`
- `+2`: `DUMMY`
- `+3`: `NOOP`
