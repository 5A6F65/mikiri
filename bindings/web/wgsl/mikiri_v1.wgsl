// Mikiri v1 WebGPU Compute Shaders (mikiri_v1.wgsl)
//
// Supports four-player Riichi and three-player Sanma.
// Reads the exact same 64-byte-aligned BF16 (or FP32) Safetensors weights as C++17 & WASM:
//   - BF16 matrix weights are packed 2x uint16 per u32 and unpacked into FP32 registers via
//     `bitcast<f32>((word >> shift) << 16u)` with full FP32 accumulation.
//   - Embeddings, RMSNorms, RoPE, softmax, and ReLU^2 activation squares stay strictly in FP32
//     to guarantee zero FP16 overflow on squared activations.

// ---------------------------------------------------------------------------
// 1. Field Embedding Sum + Key Bias + Norm-Preserving Alpha Rotation
// ---------------------------------------------------------------------------

struct EmbedParams {
    frames: u32,
    keys: u32,
    slots: u32,
    width: u32,
    cell_vocab: u32,
    log_alpha: f32,
    rope_base: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> embed_params: EmbedParams;
// Cells packed as i32 [frames * keys * slots] (-1 = absent).
@group(0) @binding(1) var<storage, read> embed_cells: array<i32>;
@group(0) @binding(2) var<storage, read> embed_cell_table: array<f32>;  // [cell_vocab, width]
@group(0) @binding(3) var<storage, read> embed_key_table: array<f32>;   // [keys, width]
@group(0) @binding(4) var<storage, read_write> embed_out: array<f32>;   // [frames * keys, width]

@compute @workgroup_size(64, 1, 1)
fn embed_and_rotate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_d = embed_params.width / 2u;
    let total_rows = embed_params.frames * embed_params.keys;
    let row = gid.y;
    let j = gid.x;
    if (row >= total_rows || j >= half_d) {
        return;
    }
    let key_idx = row % embed_params.keys;
    let slot_base = row * embed_params.slots;

    var v0 = embed_key_table[key_idx * embed_params.width + j];
    var v1 = embed_key_table[key_idx * embed_params.width + (half_d + j)];

    for (var s: u32 = 0u; s < embed_params.slots; s = s + 1u) {
        let cid = embed_cells[slot_base + s];
        if (cid >= 0 && u32(cid) < embed_params.cell_vocab) {
            let base = u32(cid) * embed_params.width;
            v0 = v0 + embed_cell_table[base + j];
            v1 = v1 + embed_cell_table[base + (half_d + j)];
        }
    }

    let exponent = f32(j) / f32(half_d);
    let inv_freq = 1.0 / pow(embed_params.rope_base, exponent);
    let angle = embed_params.log_alpha * inv_freq;
    let c = cos(angle);
    let sn = sin(angle);

    let out_base = row * embed_params.width;
    embed_out[out_base + j] = v0 * c - v1 * sn;
    embed_out[out_base + (half_d + j)] = v1 * c + v0 * sn;
}

// ---------------------------------------------------------------------------
// 2. FP32 RMSNorm (weightless pre-folded or weighted output_norm)
// ---------------------------------------------------------------------------

struct RmsNormParams {
    rows: u32,
    dim: u32,
    use_weight: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> rms_params: RmsNormParams;
@group(0) @binding(1) var<storage, read> rms_in: array<f32>;
@group(0) @binding(2) var<storage, read> rms_weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> rms_out: array<f32>;

var<workgroup> rms_partial: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn rmsnorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    if (row >= rms_params.rows) {
        return;
    }
    let tid = lid.x;
    let base = row * rms_params.dim;

    var sum_sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < rms_params.dim) {
        let v = rms_in[base + i];
        sum_sq = sum_sq + v * v;
        i = i + 64u;
    }
    rms_partial[tid] = sum_sq;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            rms_partial[tid] = rms_partial[tid] + rms_partial[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    let inv_rms = inverseSqrt(rms_partial[0] / f32(rms_params.dim) + rms_params.eps);
    i = tid;
    while (i < rms_params.dim) {
        var val = rms_in[base + i] * inv_rms;
        if (rms_params.use_weight != 0u) {
            val = val * rms_weight[i];
        }
        rms_out[base + i] = val;
        i = i + 64u;
    }
}

// ---------------------------------------------------------------------------
// 3. Tiled F32 x BF16 (and F32 x F32) Matrix Multiplication with FP32 Accum
//    C[M, N] = A[M, K] @ B[N, K]^T (+ bias[N] if add_bias != 0)
// ---------------------------------------------------------------------------

struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    add_bias: u32,
};

@group(0) @binding(0) var<uniform> gemm_params: GemmParams;
@group(0) @binding(1) var<storage, read> gemm_a: array<f32>;        // [M, K]
@group(0) @binding(2) var<storage, read> gemm_b_bf16: array<u32>;   // [N * K / 2] packed BF16
@group(0) @binding(3) var<storage, read> gemm_bias: array<f32>;     // [N]
@group(0) @binding(4) var<storage, read_write> gemm_c: array<f32>;  // [M, N]

fn unpack_bf16_at(linear_idx: u32) -> f32 {
    let word = gemm_b_bf16[linear_idx >> 1u];
    let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, (linear_idx & 1u) != 0u);
    return bitcast<f32>(bits);
}

var<workgroup> tile_a: array<f32, 256>;  // 16 x 16
var<workgroup> tile_b: array<f32, 256>;  // 16 x 16

@compute @workgroup_size(16, 16, 1)
fn gemm_bf16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * 16u + lid.y;
    let col = wg.x * 16u + lid.x;
    var acc: f32 = 0.0;

    let num_tiles = (gemm_params.k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let k_a = t * 16u + lid.x;
        let k_b = t * 16u + lid.y;
        var a_val: f32 = 0.0;
        if (row < gemm_params.m && k_a < gemm_params.k) {
            a_val = gemm_a[row * gemm_params.k + k_a];
        }
        var b_val: f32 = 0.0;
        if (col < gemm_params.n && k_b < gemm_params.k) {
            b_val = unpack_bf16_at(col * gemm_params.k + k_b);
        }
        tile_a[lid.y * 16u + lid.x] = a_val;
        tile_b[lid.y * 16u + lid.x] = b_val;
        workgroupBarrier();

        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
            acc = acc + tile_a[lid.y * 16u + kk] * tile_b[kk * 16u + lid.x];
        }
        workgroupBarrier();
    }

    if (row < gemm_params.m && col < gemm_params.n) {
        if (gemm_params.add_bias != 0u) {
            acc = acc + gemm_bias[col];
        }
        gemm_c[row * gemm_params.n + col] = acc;
    }
}

@group(0) @binding(5) var<storage, read> gemm_b_f32: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn gemm_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * 16u + lid.y;
    let col = wg.x * 16u + lid.x;
    var acc: f32 = 0.0;

    let num_tiles = (gemm_params.k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let k_a = t * 16u + lid.x;
        let k_b = t * 16u + lid.y;
        var a_val: f32 = 0.0;
        if (row < gemm_params.m && k_a < gemm_params.k) {
            a_val = gemm_a[row * gemm_params.k + k_a];
        }
        var b_val: f32 = 0.0;
        if (col < gemm_params.n && k_b < gemm_params.k) {
            b_val = gemm_b_f32[col * gemm_params.k + k_b];
        }
        tile_a[lid.y * 16u + lid.x] = a_val;
        tile_b[lid.y * 16u + lid.x] = b_val;
        workgroupBarrier();

        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
            acc = acc + tile_a[lid.y * 16u + kk] * tile_b[kk * 16u + lid.x];
        }
        workgroupBarrier();
    }

    if (row < gemm_params.m && col < gemm_params.n) {
        if (gemm_params.add_bias != 0u) {
            acc = acc + gemm_bias[col];
        }
        gemm_c[row * gemm_params.n + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// 4. Temporal QK-Norm + RoPE + Ring KV Write (or Read-Only Probe Overlay)
// ---------------------------------------------------------------------------

struct TemporalPrepParams {
    frames: u32,
    keys: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    ring_cap: u32,      // window - 1
    base_pos: u32,      // starting logical frame position
    layer_idx: u32,
    write_ring: u32,    // 1 = commit directly into ring_kv; 0 = probe mode (write only to new_kv)
    rms_eps: f32,
    rope_base: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> tprep: TemporalPrepParams;
@group(0) @binding(1) var<storage, read> tprep_qkv: array<f32>;         // [frames * keys, (h_q + 2*h_kv)*d]
@group(0) @binding(2) var<storage, read> tprep_q_norm: array<f32>;      // [d]
@group(0) @binding(3) var<storage, read> tprep_k_norm: array<f32>;      // [d]
@group(0) @binding(4) var<storage, read_write> tprep_q_out: array<f32>; // [frames * keys * h_q, d]
@group(0) @binding(5) var<storage, read_write> tprep_k_new: array<f32>; // [frames * keys * h_kv, d]
@group(0) @binding(6) var<storage, read_write> tprep_v_new: array<f32>; // [frames * keys * h_kv, d]
// Resident GPU RingHistory: [layers, 2 (K/V), keys * h_kv, ring_cap, d] in FP32.
@group(0) @binding(7) var<storage, read_write> tprep_ring_kv: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn temporal_qk_norm_rope_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;  // [0 .. frames * keys)
    let total_rows = tprep.frames * tprep.keys;
    if (row >= total_rows) {
        return;
    }
    let f = row / tprep.keys;
    let k_idx = row % tprep.keys;
    let pos = tprep.base_pos + f;
    let d = tprep.head_dim;
    let half_d = d / 2u;
    let qkv_stride = (tprep.h_q + 2u * tprep.h_kv) * d;
    let qkv_base = row * qkv_stride;

    // 1. Normalize + RoPE Q heads.
    for (var h: u32 = 0u; h < tprep.h_q; h = h + 1u) {
        let src = qkv_base + h * d;
        var sq: f32 = 0.0;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            let v = tprep_qkv[src + i];
            sq = sq + v * v;
        }
        let inv_rms = inverseSqrt(sq / f32(d) + tprep.rms_eps);
        let dst = (row * tprep.h_q + h) * d;
        for (var j: u32 = 0u; j < half_d; j = j + 1u) {
            let x0 = tprep_qkv[src + j] * inv_rms * tprep_q_norm[j];
            let x1 = tprep_qkv[src + half_d + j] * inv_rms * tprep_q_norm[half_d + j];
            let angle = f32(pos) / pow(tprep.rope_base, f32(j) / f32(half_d));
            let c = cos(angle);
            let sn = sin(angle);
            tprep_q_out[dst + j] = x0 * c - x1 * sn;
            tprep_q_out[dst + half_d + j] = x1 * c + x0 * sn;
        }
    }

    // 2. Normalize + RoPE K heads, copy V heads, and optionally write to ring_kv.
    let kv_slots = tprep.keys * tprep.h_kv;
    let layer_stride = 2u * kv_slots * tprep.ring_cap * d;
    let ring_slot = pos % tprep.ring_cap;

    for (var h: u32 = 0u; h < tprep.h_kv; h = h + 1u) {
        let k_src = qkv_base + (tprep.h_q + h) * d;
        let v_src = qkv_base + (tprep.h_q + tprep.h_kv + h) * d;
        var sq: f32 = 0.0;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            let v = tprep_qkv[k_src + i];
            sq = sq + v * v;
        }
        let inv_rms = inverseSqrt(sq / f32(d) + tprep.rms_eps);
        let dst = (row * tprep.h_kv + h) * d;
        let kv_line = k_idx * tprep.h_kv + h;
        let ring_k_base = tprep.layer_idx * layer_stride + (kv_line * tprep.ring_cap + ring_slot) * d;
        let ring_v_base = tprep.layer_idx * layer_stride + kv_slots * tprep.ring_cap * d + (kv_line * tprep.ring_cap + ring_slot) * d;

        for (var j: u32 = 0u; j < half_d; j = j + 1u) {
            let x0 = tprep_qkv[k_src + j] * inv_rms * tprep_k_norm[j];
            let x1 = tprep_qkv[k_src + half_d + j] * inv_rms * tprep_k_norm[half_d + j];
            let angle = f32(pos) / pow(tprep.rope_base, f32(j) / f32(half_d));
            let c = cos(angle);
            let sn = sin(angle);
            let rk0 = x0 * c - x1 * sn;
            let rk1 = x1 * c + x0 * sn;
            tprep_k_new[dst + j] = rk0;
            tprep_k_new[dst + half_d + j] = rk1;
            let v0 = tprep_qkv[v_src + j];
            let v1 = tprep_qkv[v_src + half_d + j];
            tprep_v_new[dst + j] = v0;
            tprep_v_new[dst + half_d + j] = v1;
            if (tprep.write_ring != 0u) {
                tprep_ring_kv[ring_k_base + j] = rk0;
                tprep_ring_kv[ring_k_base + half_d + j] = rk1;
                tprep_ring_kv[ring_v_base + j] = v0;
                tprep_ring_kv[ring_v_base + half_d + j] = v1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Causal Sliding-Window Temporal GQA over RingHistory + Current Chunk
// ---------------------------------------------------------------------------

struct TemporalAttnParams {
    frames: u32,
    keys: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    window: u32,
    ring_cap: u32,
    base_pos: u32,
    valid_hist: u32,    // min(base_pos, ring_cap)
    layer_idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> tattn: TemporalAttnParams;
@group(0) @binding(1) var<storage, read> tattn_q: array<f32>;       // [frames * keys * h_q, d]
@group(0) @binding(2) var<storage, read> tattn_k_new: array<f32>;   // [frames * keys * h_kv, d]
@group(0) @binding(3) var<storage, read> tattn_v_new: array<f32>;   // [frames * keys * h_kv, d]
@group(0) @binding(4) var<storage, read> tattn_ring_kv: array<f32>; // [layers, 2, keys*h_kv, ring_cap, d]
@group(0) @binding(5) var<storage, read_write> tattn_out: array<f32>; // [frames * keys, h_q * d]

@compute @workgroup_size(64, 1, 1)
fn temporal_gqa_attend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = tattn.frames * tattn.keys * tattn.h_q;
    if (idx >= total) {
        return;
    }
    let h = idx % tattn.h_q;
    let row = idx / tattn.h_q;
    let f = row / tattn.keys;
    let k_idx = row % tattn.keys;
    let kv_h = h / (tattn.h_q / tattn.h_kv);
    let d = tattn.head_dim;
    let q_base = idx * d;
    let scale = inverseSqrt(f32(d));

    let cur_pos = tattn.base_pos + f;
    let total_avail = tattn.valid_hist + f + 1u;
    let attend_len = min(total_avail, tattn.window);
    let start_pos = cur_pos + 1u - attend_len;

    let kv_slots = tattn.keys * tattn.h_kv;
    let layer_stride = 2u * kv_slots * tattn.ring_cap * d;
    let kv_line = k_idx * tattn.h_kv + kv_h;

    // Pass 1: find max score for numerically stable FP32 softmax.
    var max_score: f32 = -1.0e30;
    for (var s: u32 = 0u; s < attend_len; s = s + 1u) {
        let p = start_pos + s;
        var dot: f32 = 0.0;
        if (p >= tattn.base_pos) {
            let cf = p - tattn.base_pos;
            let k_base = ((cf * tattn.keys + k_idx) * tattn.h_kv + kv_h) * d;
            for (var i: u32 = 0u; i < d; i = i + 1u) {
                dot = dot + tattn_q[q_base + i] * tattn_k_new[k_base + i];
            }
        } else {
            let slot = p % tattn.ring_cap;
            let rk_base = tattn.layer_idx * layer_stride + (kv_line * tattn.ring_cap + slot) * d;
            for (var i: u32 = 0u; i < d; i = i + 1u) {
                dot = dot + tattn_q[q_base + i] * tattn_ring_kv[rk_base + i];
            }
        }
        max_score = max(max_score, dot * scale);
    }

    // Pass 2: online softmax accumulation into output.
    let out_base = (row * tattn.h_q + h) * d;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        tattn_out[out_base + i] = 0.0;
    }
    var sum_exp: f32 = 0.0;
    for (var s: u32 = 0u; s < attend_len; s = s + 1u) {
        let p = start_pos + s;
        var dot: f32 = 0.0;
        if (p >= tattn.base_pos) {
            let cf = p - tattn.base_pos;
            let k_base = ((cf * tattn.keys + k_idx) * tattn.h_kv + kv_h) * d;
            for (var i: u32 = 0u; i < d; i = i + 1u) {
                dot = dot + tattn_q[q_base + i] * tattn_k_new[k_base + i];
            }
            let w = exp(dot * scale - max_score);
            sum_exp = sum_exp + w;
            for (var i: u32 = 0u; i < d; i = i + 1u) {
                tattn_out[out_base + i] = tattn_out[out_base + i] + w * tattn_v_new[k_base + i];
            }
        } else {
            let slot = p % tattn.ring_cap;
            let rk_base = tattn.layer_idx * layer_stride + (kv_line * tattn.ring_cap + slot) * d;
            let rv_base = tattn.layer_idx * layer_stride + kv_slots * tattn.ring_cap * d + (kv_line * tattn.ring_cap + slot) * d;
            for (var i: u32 = 0u; i < d; i = i + 1u) {
                dot = dot + tattn_q[q_base + i] * tattn_ring_kv[rk_base + i];
            }
            let w = exp(dot * scale - max_score);
            sum_exp = sum_exp + w;
            for (var i: u32 = 0u; i < d; i = i + 1u) {
                tattn_out[out_base + i] = tattn_out[out_base + i] + w * tattn_ring_kv[rv_base + i];
            }
        }
    }
    let inv_sum = 1.0 / sum_exp;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        tattn_out[out_base + i] = tattn_out[out_base + i] * inv_sum;
    }
}

// ---------------------------------------------------------------------------
// 6. Spatial QK-Norm + Full K x K Multi-Head Attention
// ---------------------------------------------------------------------------

struct SpatialParams {
    frames: u32,
    keys: u32,
    heads: u32,
    head_dim: u32,
    rms_eps: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> sp: SpatialParams;
@group(0) @binding(1) var<storage, read> sp_qkv: array<f32>;         // [frames * keys, 3 * heads * d]
@group(0) @binding(2) var<storage, read> sp_q_norm: array<f32>;      // [d]
@group(0) @binding(3) var<storage, read> sp_k_norm: array<f32>;      // [d]
@group(0) @binding(4) var<storage, read_write> sp_q_buf: array<f32>; // [frames * keys * heads, d]
@group(0) @binding(5) var<storage, read_write> sp_k_buf: array<f32>; // [frames * keys * heads, d]
@group(0) @binding(6) var<storage, read_write> sp_out: array<f32>;   // [frames * keys, heads * d]

@compute @workgroup_size(64, 1, 1)
fn spatial_qk_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = sp.frames * sp.keys * sp.heads;
    if (idx >= total) {
        return;
    }
    let h = idx % sp.heads;
    let row = idx / sp.heads;
    let d = sp.head_dim;
    let sd = sp.heads * d;
    let q_src = row * 3u * sd + h * d;
    let k_src = row * 3u * sd + sd + h * d;

    var sq_q: f32 = 0.0;
    var sq_k: f32 = 0.0;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        let qv = sp_qkv[q_src + i];
        let kv = sp_qkv[k_src + i];
        sq_q = sq_q + qv * qv;
        sq_k = sq_k + kv * kv;
    }
    let inv_q = inverseSqrt(sq_q / f32(d) + sp.rms_eps);
    let inv_k = inverseSqrt(sq_k / f32(d) + sp.rms_eps);
    let dst = idx * d;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        sp_q_buf[dst + i] = sp_qkv[q_src + i] * inv_q * sp_q_norm[i];
        sp_k_buf[dst + i] = sp_qkv[k_src + i] * inv_k * sp_k_norm[i];
    }
}

@compute @workgroup_size(64, 1, 1)
fn spatial_mha_attend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = sp.frames * sp.keys * sp.heads;
    if (idx >= total) {
        return;
    }
    let h = idx % sp.heads;
    let row = idx / sp.heads;
    let f = row / sp.keys;
    let d = sp.head_dim;
    let sd = sp.heads * d;
    let scale = inverseSqrt(f32(d));
    let q_base = idx * d;

    var max_s: f32 = -1.0e30;
    for (var kk: u32 = 0u; kk < sp.keys; kk = kk + 1u) {
        let k_base = ((f * sp.keys + kk) * sp.heads + h) * d;
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            dot = dot + sp_q_buf[q_base + i] * sp_k_buf[k_base + i];
        }
        max_s = max(max_s, dot * scale);
    }

    let out_base = idx * d;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        sp_out[out_base + i] = 0.0;
    }
    var sum_exp: f32 = 0.0;
    for (var kk: u32 = 0u; kk < sp.keys; kk = kk + 1u) {
        let k_base = ((f * sp.keys + kk) * sp.heads + h) * d;
        let v_base = (f * sp.keys + kk) * 3u * sd + 2u * sd + h * d;
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            dot = dot + sp_q_buf[q_base + i] * sp_k_buf[k_base + i];
        }
        let w = exp(dot * scale - max_s);
        sum_exp = sum_exp + w;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            sp_out[out_base + i] = sp_out[out_base + i] + w * sp_qkv[v_base + i];
        }
    }
    let inv_sum = 1.0 / sum_exp;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        sp_out[out_base + i] = sp_out[out_base + i] * inv_sum;
    }
}

// ---------------------------------------------------------------------------
// 7. Elementwise Activations & Residual Add (Strictly FP32)
// ---------------------------------------------------------------------------

struct ElemParams {
    count: u32,
    inner_width: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> elem_params: ElemParams;
@group(0) @binding(1) var<storage, read_write> elem_x: array<f32>;
@group(0) @binding(2) var<storage, read> elem_y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn relu2_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= elem_params.count) {
        return;
    }
    let v = max(elem_x[i], 0.0);
    elem_x[i] = v * v;
}

@compute @workgroup_size(64, 1, 1)
fn swiglu_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= elem_params.count) {
        return;
    }
    let w = elem_params.inner_width;
    let row = i / w;
    let col = i % w;
    let g = elem_y[row * 2u * w + col];
    let v = elem_y[row * 2u * w + w + col];
    let silu = g / (1.0 + exp(-g));
    elem_x[i] = silu * v;
}

@compute @workgroup_size(64, 1, 1)
fn residual_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= elem_params.count) {
        return;
    }
    elem_x[i] = elem_x[i] + elem_y[i];
}

// ---------------------------------------------------------------------------
// 8. Policy Readout Masking & FP32 Softmax
// ---------------------------------------------------------------------------

struct SoftmaxParams {
    frames: u32,
    actions: u32,
    tile_actions: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> sm_params: SoftmaxParams;
@group(0) @binding(1) var<storage, read> sm_tile_logits: array<f32>;    // [frames, tile_actions]
@group(0) @binding(2) var<storage, read> sm_global_logits: array<f32>;  // [frames, global_actions]
@group(0) @binding(3) var<storage, read> sm_legal_mask: array<u32>;     // [frames * actions] (0/1)
@group(0) @binding(4) var<storage, read_write> sm_logits: array<f32>;   // [frames, actions]
@group(0) @binding(5) var<storage, read_write> sm_probs: array<f32>;    // [frames, actions]

@compute @workgroup_size(1, 1, 1)
fn readout_mask_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= sm_params.frames) {
        return;
    }
    let a_cnt = sm_params.actions;
    let ta = sm_params.tile_actions;
    let ga = a_cnt - ta;
    let out_base = f * a_cnt;

    var max_v: f32 = -1.0e30;
    for (var a: u32 = 0u; a < a_cnt; a = a + 1u) {
        var raw: f32 = 0.0;
        if (a < ta) {
            raw = sm_tile_logits[f * ta + a];
        } else {
            raw = sm_global_logits[f * ga + (a - ta)];
        }
        let is_legal = sm_legal_mask[out_base + a] != 0u;
        let masked = select(-1.0e30, raw, is_legal);
        sm_logits[out_base + a] = masked;
        max_v = max(max_v, masked);
    }

    var sum_e: f32 = 0.0;
    for (var a: u32 = 0u; a < a_cnt; a = a + 1u) {
        let is_legal = sm_legal_mask[out_base + a] != 0u;
        let e = select(0.0, exp(sm_logits[out_base + a] - max_v), is_legal);
        sm_probs[out_base + a] = e;
        sum_e = sum_e + e;
    }
    let inv_s = select(0.0, 1.0 / sum_e, sum_e > 0.0);
    for (var a: u32 = 0u; a < a_cnt; a = a + 1u) {
        sm_probs[out_base + a] = sm_probs[out_base + a] * inv_s;
    }
}

// ---------------------------------------------------------------------------
// 9. Outcome Decoder Tile Danger Gather & Softmax
// ---------------------------------------------------------------------------

struct TileDangerParams {
    frames: u32,
    tile_keys: u32,
    red_count: u32,
    opponents: u32,
    danger_classes: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> td_params: TileDangerParams;
// Raw tile danger head logits: [frames * tile_keys, 2 * opponents * danger_classes]
@group(0) @binding(1) var<storage, read> td_raw: array<f32>;
@group(0) @binding(2) var<storage, read> td_red_rows: array<u32>;
// Output probabilities: [frames, tile_keys + red_count, opponents, danger_classes]
@group(0) @binding(3) var<storage, read_write> td_probs: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn outcome_tile_danger_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let phys = td_params.tile_keys + td_params.red_count;
    let total = td_params.frames * phys * td_params.opponents;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let opp = idx % td_params.opponents;
    let pt_idx = (idx / td_params.opponents) % phys;
    let f = idx / (phys * td_params.opponents);
    let c = td_params.danger_classes;
    let ot = td_params.opponents * c;

    let is_red = pt_idx >= td_params.tile_keys;
    var row: u32 = pt_idx;
    if (is_red) {
        row = td_red_rows[pt_idx - td_params.tile_keys];
    }
    let slot = select(0u, 1u, is_red);
    let src_base = (f * td_params.tile_keys + row) * (2u * ot) + slot * ot + opp * c;
    let dst_base = idx * c;

    var max_v: f32 = -1.0e30;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        max_v = max(max_v, td_raw[src_base + k]);
    }
    var sum_e: f32 = 0.0;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        let e = exp(td_raw[src_base + k] - max_v);
        td_probs[dst_base + k] = e;
        sum_e = sum_e + e;
    }
    let inv_s = 1.0 / sum_e;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        td_probs[dst_base + k] = td_probs[dst_base + k] * inv_s;
    }
}

// ---------------------------------------------------------------------------
// 10. Key-Row Slice Extraction (Tile Rows [0..tile_keys) or Register [keys-1])
// ---------------------------------------------------------------------------

struct SliceParams {
    frames: u32,
    src_keys: u32,
    start_key: u32,
    out_keys: u32,
    width: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> slice_params: SliceParams;
@group(0) @binding(1) var<storage, read> slice_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> slice_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn extract_key_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = slice_params.frames * slice_params.out_keys * slice_params.width;
    if (idx >= total) {
        return;
    }
    let col = idx % slice_params.width;
    let out_row = idx / slice_params.width;
    let f = out_row / slice_params.out_keys;
    let k = out_row % slice_params.out_keys;
    let src_row = f * slice_params.src_keys + (slice_params.start_key + k);
    slice_out[idx] = slice_in[src_row * slice_params.width + col];
}

// ---------------------------------------------------------------------------
// 11. Outcome Action-Ending Softmax ([frames, actions, ending_classes])
// ---------------------------------------------------------------------------

struct OutcomeActionParams {
    frames: u32,
    actions: u32,
    tile_actions: u32,
    ending_classes: u32,
};

@group(0) @binding(0) var<uniform> oa_params: OutcomeActionParams;
@group(0) @binding(1) var<storage, read> oa_tile_logits: array<f32>;
@group(0) @binding(2) var<storage, read> oa_global_logits: array<f32>;
@group(0) @binding(3) var<storage, read> oa_legal_mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> oa_probs: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn outcome_action_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = oa_params.frames * oa_params.actions;
    if (idx >= total) {
        return;
    }
    let a = idx % oa_params.actions;
    let f = idx / oa_params.actions;
    let c = oa_params.ending_classes;
    let dst_base = idx * c;
    if (oa_legal_mask[idx] == 0u) {
        for (var k: u32 = 0u; k < c; k = k + 1u) {
            oa_probs[dst_base + k] = 0.0;
        }
        return;
    }
    let ta = oa_params.tile_actions;
    let ga = oa_params.actions - ta;
    let is_tile = a < ta;
    var src_base: u32 = 0u;
    if (is_tile) {
        src_base = (f * ta + a) * c;
    } else {
        src_base = (f * ga + (a - ta)) * c;
    }

    var max_v: f32 = -1.0e30;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        var v: f32 = 0.0;
        if (is_tile) {
            v = oa_tile_logits[src_base + k];
        } else {
            v = oa_global_logits[src_base + k];
        }
        max_v = max(max_v, v);
    }
    var sum_e: f32 = 0.0;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        var v: f32 = 0.0;
        if (is_tile) {
            v = oa_tile_logits[src_base + k];
        } else {
            v = oa_global_logits[src_base + k];
        }
        let e = exp(v - max_v);
        oa_probs[dst_base + k] = e;
        sum_e = sum_e + e;
    }
    let inv_s = 1.0 / sum_e;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        oa_probs[dst_base + k] = oa_probs[dst_base + k] * inv_s;
    }
}

// ---------------------------------------------------------------------------
// 12. Atomic Post-Attention Ring KV Commit (prevents wraparound clobber)
// ---------------------------------------------------------------------------

struct RingCommitParams {
    frames: u32,
    keys: u32,
    h_kv: u32,
    head_dim: u32,
    ring_cap: u32,
    base_pos: u32,
    layer_idx: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> rc_params: RingCommitParams;
@group(0) @binding(1) var<storage, read> rc_k_new: array<f32>;
@group(0) @binding(2) var<storage, read> rc_v_new: array<f32>;
@group(0) @binding(3) var<storage, read_write> rc_ring_kv: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn temporal_ring_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let keep = min(rc_params.frames, rc_params.ring_cap);
    let start_f = rc_params.frames - keep;
    let total = keep * rc_params.keys * rc_params.h_kv * rc_params.head_dim;
    if (idx >= total) {
        return;
    }
    let d = rc_params.head_dim;
    let i = idx % d;
    let kv_row = idx / d;
    let h = kv_row % rc_params.h_kv;
    let row = kv_row / rc_params.h_kv;
    let f = start_f + (row / rc_params.keys);
    let k_idx = row % rc_params.keys;
    let slot = (rc_params.base_pos + f) % rc_params.ring_cap;

    let src_idx = ((f * rc_params.keys + k_idx) * rc_params.h_kv + h) * d + i;
    let kv_slots = rc_params.keys * rc_params.h_kv;
    let layer_stride = 2u * kv_slots * rc_params.ring_cap * d;
    let kv_line = k_idx * rc_params.h_kv + h;
    let k_dst = rc_params.layer_idx * layer_stride + (kv_line * rc_params.ring_cap + slot) * d + i;
    let v_dst = k_dst + kv_slots * rc_params.ring_cap * d;
    rc_ring_kv[k_dst] = rc_k_new[src_idx];
    rc_ring_kv[v_dst] = rc_v_new[src_idx];
}

// ---------------------------------------------------------------------------
// 13. Outcome Decoder Query Prep (Optional Q-Norm + Temporal RoPE)
// ---------------------------------------------------------------------------

struct OutcomeQPrepParams {
    frames: u32,
    keys: u32,
    heads: u32,
    head_dim: u32,
    base_pos: u32,
    use_q_norm: u32,
    use_rope: u32,
    rms_eps: f32,
    rope_base: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> oqp: OutcomeQPrepParams;
@group(0) @binding(1) var<storage, read_write> oqp_q: array<f32>;
@group(0) @binding(2) var<storage, read> oqp_q_norm: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn outcome_q_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = oqp.frames * oqp.keys * oqp.heads;
    if (idx >= total) {
        return;
    }
    let row = idx / oqp.heads;
    let f = row / oqp.keys;
    let pos = oqp.base_pos + f;
    let d = oqp.head_dim;
    let half_d = d / 2u;
    let base = idx * d;

    if (oqp.use_q_norm != 0u) {
        var sq: f32 = 0.0;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            let v = oqp_q[base + i];
            sq = sq + v * v;
        }
        let inv_rms = inverseSqrt(sq / f32(d) + oqp.rms_eps);
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            oqp_q[base + i] = oqp_q[base + i] * inv_rms * oqp_q_norm[i];
        }
    }
    if (oqp.use_rope != 0u) {
        for (var j: u32 = 0u; j < half_d; j = j + 1u) {
            let x0 = oqp_q[base + j];
            let x1 = oqp_q[base + half_d + j];
            let angle = f32(pos) / pow(oqp.rope_base, f32(j) / f32(half_d));
            let c = cos(angle);
            let sn = sin(angle);
            oqp_q[base + j] = x0 * c - x1 * sn;
            oqp_q[base + half_d + j] = x1 * c + x0 * sn;
        }
    }
}
