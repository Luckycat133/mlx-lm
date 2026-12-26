# Copyright © 2025 Apple Inc.

"""BitNet's ternary matmul Metal kernel."""

import mlx.core as mx

__all__ = [
    "bitlinear_matmul",
    "make_bitlinear_kernel",
]


def make_bitlinear_kernel():
    """
    Custom Metal kernel that performs matrix multiplication directly on
    packed weights and scales the output. This eliminates the need to
    store unpacked weights in memory.
    """
    source = """
    constexpr uint M = 4;
    constexpr uint BLOCK = 32;

    const uint packed_out = out_features / 4;
    const uint in_offset = thread_position_in_grid.x;
    const uint row_base = thread_position_in_grid.y * RN;
    const uint batch_base = thread_position_in_grid.z * BM;

    float sum[BM][RN][4];
    for (uint b = 0; b < BM; ++b) {
        for (uint r = 0; r < RN; ++r) {
            for (uint k = 0; k < 4; ++k) {
                sum[b][r][k] = 0.0f;
            }
        }
    }

    const device T* x_ptrs[BM];
    for (uint b = 0; b < BM; ++b) {
        uint bi = min(batch_base + b, total_batch - 1);
        x_ptrs[b] = x + size_t(bi) * in_features;
    }

    const device uint8_t* w_ptrs[RN];
    for (uint r = 0; r < RN; ++r) {
        uint ri = min(row_base + r, packed_out - 1);
        w_ptrs[r] = packed_weights + size_t(ri) * in_features;
    }

    for (uint i = in_offset * M; i < in_features; i += BLOCK * M) {
        float v[BM][M];
        for (uint b = 0; b < BM; ++b) {
            for (uint j = 0; j < M; ++j) {
                v[b][j] = (aligned_k || i + j < in_features)
                    ? static_cast<float>(x_ptrs[b][i + j])
                    : 0.0f;
            }
        }

        for (uint r = 0; r < RN; ++r) {
            uchar4 wv;
            if (aligned_k) {
                wv = uchar4(*reinterpret_cast<const device packed_uchar4*>(w_ptrs[r] + i));
            } else {
                for (uint j = 0; j < M; ++j) {
                    wv[j] = (i + j < in_features) ? w_ptrs[r][i + j] : 0;
                }
            }
            for (uint j = 0; j < M; ++j) {
                uint8_t w = wv[j];
                float w0 = float(int(w & 3) - 1);
                float w1 = float(int((w >> 2) & 3) - 1);
                float w2 = float(int((w >> 4) & 3) - 1);
                float w3 = float(int((w >> 6) & 3) - 1);
                for (uint b = 0; b < BM; ++b) {
                    float xv = v[b][j];
                    sum[b][r][0] += xv * w0;
                    sum[b][r][1] += xv * w1;
                    sum[b][r][2] += xv * w2;
                    sum[b][r][3] += xv * w3;
                }
            }
        }
    }

    float scale = invert_weight_scales
        ? 1.0f / static_cast<float>(weight_scale[0])
        : static_cast<float>(weight_scale[0]);
    for (uint b = 0; b < BM; ++b) {
        uint bi = batch_base + b;
        for (uint r = 0; r < RN; ++r) {
            uint ri = row_base + r;
            float s0 = simd_sum(sum[b][r][0]);
            float s1 = simd_sum(sum[b][r][1]);
            float s2 = simd_sum(sum[b][r][2]);
            float s3 = simd_sum(sum[b][r][3]);
            if (in_offset == 0 && bi < total_batch && ri < packed_out) {
                size_t base_out = size_t(bi) * out_features + ri;
                out[base_out + 0 * packed_out] = static_cast<T>(s0 * scale);
                out[base_out + 1 * packed_out] = static_cast<T>(s1 * scale);
                out[base_out + 2 * packed_out] = static_cast<T>(s2 * scale);
                out[base_out + 3 * packed_out] = static_cast<T>(s3 * scale);
            }
        }
    }
    """

    return mx.fast.metal_kernel(
        name="bitlinear_matmul",
        input_names=["x", "packed_weights", "weight_scale", "total_batch"],
        output_names=["out"],
        source=source,
    )


_bitlinear_kernel = make_bitlinear_kernel()


def bitlinear_matmul(
    x: mx.array,
    packed_weights: mx.array,
    weight_scale: mx.array,
    *,
    out_features: int,
    invert_weight_scales: bool,
) -> mx.array:
    """x times the ternary weights, packed four to a byte."""
    original_shape = x.shape
    if len(original_shape) > 2:
        x = x.reshape(-1, original_shape[-1])
    total_batch_elements, in_features = x.shape

    dtype = weight_scale.dtype
    assert x.dtype == dtype, "Wrong type for input."
    if total_batch_elements == 0 or out_features == 0:
        return mx.zeros((*original_shape[:-1], out_features), dtype=dtype)

    packed_out = out_features // 4
    bm = 1 if total_batch_elements == 1 else (2 if total_batch_elements == 2 else 4)
    rn = 2 if packed_out >= 2 else 1
    gy = (packed_out + rn - 1) // rn
    gz = (total_batch_elements + bm - 1) // bm

    out = _bitlinear_kernel(
        inputs=[
            x,
            packed_weights,
            weight_scale,
            mx.array(total_batch_elements, dtype=mx.uint32),
        ],
        template=[
            ("T", dtype),
            ("invert_weight_scales", invert_weight_scales),
            ("in_features", in_features),
            ("out_features", out_features),
            ("BM", bm),
            ("RN", rn),
            ("aligned_k", in_features % 4 == 0),
        ],
        grid=(32, gy, gz),
        threadgroup=(32, min(4, gy), 1),
        output_shapes=[(total_batch_elements, out_features)],
        output_dtypes=[dtype],
    )[0]

    if len(original_shape) > 2:
        out = out.reshape(*original_shape[:-1], out_features)
    return out
