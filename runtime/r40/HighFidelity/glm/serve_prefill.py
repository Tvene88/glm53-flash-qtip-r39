"""Reconstruct packed R40 weights for grouped BF16 prefill.

Rows are returned in original output order and columns stay in the rotated
domain. The caller applies sparse corrections to the unrotated activation,
just as in the stock R39 grouped prefill path.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .codec import eval_hyb_all_states, unpack_tailbite_l16
from .serve_kernel import NVRTC_SOURCE as _SHARED_HYB_SOURCE, ProjectionLayout


KERNEL = "r40_qtip_dense_bf16"
_THREADS = 256
_TILES_PER_BLOCK = _THREADS // 128

# Compile the same state and HYB functions as the mixed decode kernel.
NVRTC_SOURCE = _SHARED_HYB_SOURCE + r"""
#include <cuda_bf16.h>

template <int Rate>
__device__ __forceinline__ void r40_write_rate(
    const unsigned char* rows, int row_bytes, int slot, int pool_slots, const unsigned int* lut,
    unsigned int* shared_lut, __nv_bfloat162* dest, int off_map, int off_scale, int off_codes,
    int first_row, int rate_rows, int height, int width)
{
    const int column_tiles = width / 16;
    const int tile_count = (rate_rows / 16) * column_tiles;
    const int quad = threadIdx.x / 128;
    const int pair = threadIdx.x % 128;
    const int start = blockIdx.x * 2;
    if (start >= tile_count) return;

    const bool live = slot >= 0 && slot < pool_slots;
    const unsigned char* base = live ? rows + static_cast<size_t>(slot) * row_bytes : nullptr;
    if (live) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) shared_lut[i] = lut[i];
        __syncthreads();
    }

    for (int tile = start + quad; tile < tile_count; tile += gridDim.x * 2) {
        const int row_tile = tile / column_tiles;
        const int col_tile = tile - row_tile * column_tiles;
        const int stored = first_row + row_tile * 16 + pair / 8;
        int original = stored;
        float x = 0.f, y = 0.f;
        if (live) {
            original = reinterpret_cast<const short*>(base + off_map)[stored];
            if (original < 0 || original >= height) continue;
            const float scale = __half2float(reinterpret_cast<const __half*>(base + off_scale)[stored]);
            const unsigned char* packed = base + off_codes + static_cast<size_t>(tile) * (32 * Rate);
            const float2 values = r40_pair(r40_state<Rate>(packed, pair), shared_lut);
            x = values.x * scale;
            y = values.y * scale;
        }
        const size_t out_pair = static_cast<size_t>(original) * (width / 2) + col_tile * 8 + (pair & 7);
        dest[out_pair] = __floats2bfloat162_rn(x, y);
    }
}

extern "C" __global__ void r40_qtip_dense_bf16(
    const unsigned char* __restrict__ rows, int row_bytes, int pool_slots, const int* __restrict__ slots,
    int off_map, int off_scale, int off_c2, int off_c3, int n2, const unsigned int* __restrict__ lut,
    __nv_bfloat162* __restrict__ output, int height, int width)
{
    __shared__ unsigned int codes[512];
    const int group = blockIdx.y;
    const int slot = slots[group];
    __nv_bfloat162* dest = output + static_cast<size_t>(group) * height * (width / 2);
    if (n2 > 0 && blockIdx.z == 0) {
        r40_write_rate<2>(rows, row_bytes, slot, pool_slots, lut, codes, dest,
                          off_map, off_scale, off_c2, 0, n2, height, width);
    } else {
        r40_write_rate<3>(rows, row_bytes, slot, pool_slots, lut + 512, codes, dest,
                          off_map, off_scale, off_c3, n2, height - n2, height, width);
    }
}
"""


@lru_cache(maxsize=2)
def _compile(device_index: int):
    import torch

    with torch.cuda.device(device_index):
        return torch.cuda._compile_kernel(NVRTC_SOURCE, KERNEL)


def precompile(device) -> None:
    """Compile on the chosen device before capturing a CUDA graph."""
    import torch

    with torch.cuda.device(device):
        _compile(torch.cuda.current_device())


def dense_bf16(rows, slots, layout: ProjectionLayout, lut_u32, out=None):
    """Return contiguous CUDA BF16 [slots, output features, input features].

    The pool and lookup tables follow the mixed GEMV layout. Supply a validated
    archive with a complete output-row permutation. Invalid slots produce zero
    matrices. An optional independent output buffer can be reused under capture.
    """
    import torch

    if (not rows.is_cuda or rows.ndim != 2 or rows.shape[1] != layout.row_bytes
            or slots.ndim != 1 or slots.numel() > 65535 or lut_u32.shape != (2, 512)):
        raise ValueError("Invalid R40 pool, slots, or lookup table shape")
    groups = slots.numel()
    height, width = layout.out_features, layout.in_features
    shape = (groups, height, width)
    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=rows.device)
    elif out.shape != shape:
        raise ValueError("Unexpected BF16 reconstruction output shape")
    for tensor, dtype in ((rows, torch.uint8), (slots, torch.int32),
                          (lut_u32, torch.int32), (out, torch.bfloat16)):
        if tensor.device != rows.device or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("R40 prefill tensors must be contiguous with the expected dtype on the pool device")
    if not groups:
        return out
    if rows.data_ptr() % 2 or out.data_ptr() % 4:
        raise ValueError("R40 prefill pool and BF16 output require 2- and 4-byte alignment")
    if out.untyped_storage().data_ptr() in {
            item.untyped_storage().data_ptr() for item in (rows, slots, lut_u32)}:
        raise ValueError("R40 prefill output may not alias an input")

    tiles = (max(layout.n2, layout.n3) // 16) * (width // 16)
    gx = min((tiles + _TILES_PER_BLOCK - 1) // _TILES_PER_BLOCK, 256)
    rates = 2 if layout.n2 and layout.n3 else 1
    with torch.cuda.device(rows.device):
        kernel = _compile(rows.device.index)
        kernel(grid=(gx, groups, rates), block=(_THREADS, 1, 1),
               args=[rows, layout.row_bytes, rows.shape[0], slots, layout.map_offset, layout.scale_offset,
                     layout.c2_offset, layout.c3_offset, layout.n2, lut_u32, out, height, width])
    return out


def dense_bf16_reference(rows, slots, layout: ProjectionLayout, luts):
    """Reconstruct the same BF16 matrices on CPU using NumPy trellis decoding."""
    import torch

    rows, slots = np.asarray(rows), np.asarray(slots)
    if (rows.dtype != np.uint8 or rows.ndim != 2 or rows.shape[1] != layout.row_bytes
            or slots.ndim != 1 or slots.dtype.kind not in "iu"):
        raise ValueError("Invalid CPU R40 pool or slots")
    height, width = layout.out_features, layout.in_features
    groups = ((2, 0, layout.n2, layout.c2_offset), (3, layout.n2, height, layout.c3_offset))
    if set(luts) != {rate for rate, first, last, _ in groups if first < last}:
        raise ValueError("Lookup tables must match the row schedule")
    lookup = {rate: eval_hyb_all_states(table) for rate, table in luts.items()}
    output = torch.zeros((len(slots), height, width), dtype=torch.bfloat16)
    column_tiles = width // 16
    for i, slot in enumerate(slots):
        if not 0 <= int(slot) < len(rows):
            continue
        row = np.ascontiguousarray(rows[slot])
        mapping = row[layout.map_offset:layout.map_offset + 2 * height].view("<i2")
        scales = row[layout.scale_offset:layout.scale_offset + 2 * height].view("<f2").astype(np.float32)
        if not np.array_equal(np.sort(mapping), np.arange(height)) or not np.isfinite(scales).all():
            raise ValueError("Invalid stored row map or scale")
        decoded = np.empty((height, width), dtype=np.float32)
        for rate, first, last, offset in groups:
            if first == last:
                continue
            row_tiles, tile_bytes = (last - first) // 16, 32 * rate
            packed = row[offset:offset + row_tiles * column_tiles * tile_bytes]
            packed = packed.reshape(row_tiles, column_tiles, tile_bytes)
            states = unpack_tailbite_l16(packed, M=128, step_bits=2 * rate)
            tiles = lookup[rate][states].reshape(row_tiles, column_tiles, 16, 16)
            values = tiles.transpose(0, 2, 1, 3).reshape(last - first, width)
            decoded[mapping[first:last]] = values * scales[first:last, None]
        output[i].copy_(torch.from_numpy(decoded))
    return output


def _cpu_smoke() -> None:
    """Check mixed and uniform schedules, including an independent seam oracle."""
    import torch

    from .archive import Field

    rng = np.random.default_rng(40)
    for n2 in (0, 16, 32):
        fields = {
            "map": Field(0, (32,), np.dtype("<i2")),
            "scale": Field(64, (32,), np.dtype("<f2")),
            "c2": Field(128, (n2 // 16, 2, 64), np.dtype("u1")),
            "c3": Field(128 + n2 * 8, ((32 - n2) // 16, 2, 96), np.dtype("u1")),
        }
        stride = fields["c3"].offset + fields["c3"].size
        fields["sp"] = Field(stride, (0, 6), np.dtype("u1"))
        layout = ProjectionLayout.from_archive_fields(fields, stride)
        rows = rng.integers(0, 256, size=(2, stride), dtype=np.uint8)
        maps = rows[:, :64].view("<i2")
        scales = rows[:, 64:128].view("<f2")
        maps[:] = [rng.permutation(32) for _ in rows]
        scales[:] = rng.normal(size=scales.shape)
        tables = {rate: rng.normal(size=(512, 2)).astype(np.float16)
                  for rate in (2, 3) if fields[f"c{rate}"].size}
        slots = np.array([1, -1, 0, 1, 2], dtype=np.int32)
        actual = dense_bf16_reference(rows, slots, layout, tables)
        assert actual.shape == (5, 32, 32) and actual.dtype == torch.bfloat16
        assert not actual[[1, 4]].count_nonzero() and torch.equal(actual[0], actual[3])
        for i, slot in ((0, 1), (2, 0)):
            expected = np.empty((32, 32), dtype=np.float32)
            for r in range(32):
                rate = 2 if r < n2 else 3
                field = fields[f"c{rate}"]
                tile_row = (r if rate == 2 else r - n2) // 16
                for j in range(0, 32, 2):
                    start = field.offset + (tile_row * 2 + j // 16) * 32 * rate
                    bits = np.unpackbits(rows[slot, start:start + 32 * rate])
                    bit = ((r % 16) * 8 + (j % 16) // 2) * 2 * rate
                    state = int("".join(str(b) for b in bits[(bit + np.arange(16)) % len(bits)]), 2)
                    hashed = (34_038_481 * state + 76_625_530) & 0xFFFFFFFF
                    pair = tables[rate][(hashed >> 17) & 511].astype(np.float32)
                    pair[0] *= -1 if hashed & 0x8000 else 1
                    pair[1] *= -1 if hashed & 0x80000000 else 1
                    expected[maps[slot, r], j:j + 2] = pair * np.float32(scales[slot, r])
            torch.testing.assert_close(actual[i], torch.from_numpy(expected).to(torch.bfloat16), rtol=0, atol=0)


if __name__ == "__main__":
    _cpu_smoke()
    print("R40 grouped BF16 prefill CPU smoke passed")
