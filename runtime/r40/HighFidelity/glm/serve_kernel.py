"""Compressed, dense-only R40 projection GEMV for a fixed-stride expert pool.

Rotate the input with the layer's signs and FWHT before this call. The
projection's sparse records are separate and multiply the unrotated input.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from typing import Mapping

import numpy as np

from .archive import Field
from .codec import eval_hyb_all_states, unpack_tailbite_l16


KERNEL = "r40_qtip_dense_gemv"
PAIRED_KERNEL = "r40_qtip_dense_gemv_pair"


def _mixed_warps() -> int:
    value = os.environ.get("R40_MIXED_WARPS", "4")
    if value not in ("4", "8", "16"):
        raise ValueError("R40_MIXED_WARPS must be 4, 8, or 16")
    return int(value)


def _mixed_lanes_per_row() -> int:
    value = os.environ.get("R40_MIXED_LANES_PER_ROW", "2")
    if value not in ("2", "4", "8"):
        raise ValueError("R40_MIXED_LANES_PER_ROW must be 2, 4, or 8")
    return int(value)


def mixed_fuse_gu() -> bool:
    value = os.environ.get("R40_MIXED_FUSE_GU", "0")
    if value not in ("0", "1"):
        raise ValueError("R40_MIXED_FUSE_GU must be 0 or 1")
    return value == "1"


def mixed_code_loading() -> tuple[str, int]:
    """Resolve the decode reader and its register load-ahead depth."""
    mode = os.environ.get("R40_MIXED_CODE_LOAD", "byte")
    if mode not in ("byte", "word", "warp"):
        raise ValueError("R40_MIXED_CODE_LOAD must be byte, word, or warp")
    prefetch = os.environ.get("R40_MIXED_CODE_PREFETCH", "1" if mode == "byte" else "4")
    if prefetch not in ("1", "4", "8") or (mode == "byte" and prefetch != "1"):
        raise ValueError("R40_MIXED_CODE_PREFETCH must be 1, 4, or 8 for word/warp and 1 for byte")
    if mode != "byte" and _mixed_lanes_per_row() != 8:
        raise ValueError("Packed R40 readers require R40_MIXED_LANES_PER_ROW=8")
    return mode, int(prefetch)


@dataclass(frozen=True)
class ProjectionLayout:
    row_bytes: int
    out_features: int
    in_features: int
    n2: int
    map_offset: int
    scale_offset: int
    c2_offset: int
    c3_offset: int
    sparse_offset: int
    sparse_count: int

    @classmethod
    def from_archive_fields(cls, fields: Mapping[str, Field], row_bytes: int) -> ProjectionLayout:
        """Validate one projection's fields from an opened R40 archive."""
        if set(fields) != {"map", "scale", "c2", "c3", "sp"} or not 0 < row_bytes < 2**31 or row_bytes % 16:
            raise ValueError("Invalid R40 projection fields or expert stride")
        row_map, scale, c2, c3, sp = (fields[p] for p in ("map", "scale", "c2", "c3", "sp"))
        if (len(row_map.shape) != 1 or scale.shape != row_map.shape or len(c2.shape) != 3
                or len(c3.shape) != 3 or len(sp.shape) != 2):
            raise ValueError("Unexpected R40 projection field dimensions")
        height = row_map.shape[0]
        width = c2.shape[1] * 16
        n2 = c2.shape[0] * 16
        if (height != n2 + c3.shape[0] * 16 or not 0 < height <= 32768 or not 0 < width <= 4096
                or c2.shape[1] != c3.shape[1] or c2.shape[2] != 64 or c3.shape[2] != 96 or sp.shape[1] != 6):
            raise ValueError("Invalid K2/K3 tile schedule or unsupported projection dimensions")
        previous_end = 0
        for field, dtype in ((row_map, "<i2"), (scale, "<f2"), (c2, "u1"), (c3, "u1"), (sp, "u1")):
            if (any(size < 0 for size in field.shape) or field.dtype != np.dtype(dtype)
                    or field.offset % 2 or field.offset < previous_end or field.offset + field.size > row_bytes):
                raise ValueError("Invalid R40 field dtype, offset, or footprint")
            previous_end = field.offset + field.size
        return cls(row_bytes, height, width, n2, row_map.offset, scale.offset, c2.offset, c3.offset,
                   sp.offset, sp.shape[0])

    @property
    def n3(self) -> int:
        return self.out_features - self.n2


NVRTC_SOURCE = r"""
#include <cuda_fp16.h>

#ifndef R40_MIXED_WARPS
#define R40_MIXED_WARPS 4
#endif
#ifndef R40_MIXED_LANES_PER_ROW
#define R40_MIXED_LANES_PER_ROW 2
#endif
#ifndef R40_MIXED_CODE_LOAD
#define R40_MIXED_CODE_LOAD 0
#endif
#ifndef R40_MIXED_CODE_PREFETCH
#define R40_MIXED_CODE_PREFETCH 1
#endif

template <int Rate>
__device__ __forceinline__ unsigned int r40_state(const unsigned char* tile, int pair) {
    constexpr int bytes = 32 * Rate;
    const int pos = pair * (2 * Rate);
    const int b0 = pos >> 3;
    // A K3 tile has 96 bytes. A power-of-two mask would wrap at the wrong point.
    const int b1 = (b0 + 1 == bytes) ? 0 : b0 + 1;
    const int b2 = (b1 + 1 == bytes) ? 0 : b1 + 1;
    const unsigned int window = (static_cast<unsigned int>(tile[b0]) << 16) |
        (static_cast<unsigned int>(tile[b1]) << 8) | tile[b2];
    return (window >> (8 - (pos & 7))) & 0xffffu;
}

__device__ __forceinline__ float2 r40_pair(unsigned int state, const unsigned int* lut) {
    const unsigned int h = 34038481u * state + 76625530u;
    const unsigned int raw = lut[(h >> 17) & 511u] ^ (h & 0x80008000u);
    return make_float2(
        __half2float(__ushort_as_half(static_cast<unsigned short>(raw))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(raw >> 16)))
    );
}

template <int Rate, int Lanes>
__device__ __forceinline__ float r40_dot(
    const unsigned char* codes, const unsigned int* lut, const float* x,
    int input_tiles, int row_tile, int row_local, int lane_in_row)
{
    constexpr int pairs_per_lane = 8 / Lanes;
    const unsigned char* tile = codes + static_cast<size_t>(row_tile) * input_tiles * (32 * Rate);
    const int column_pair = lane_in_row * pairs_per_lane;
    const int first_pair = row_local * 8 + column_pair;
    float acc = 0.f;
    for (int ct = 0; ct < input_tiles; ++ct) {
        const float* tile_x = x + ct * 16 + column_pair * 2;
        #pragma unroll
        for (int j = 0; j < pairs_per_lane; ++j) {
            const float2 w = r40_pair(r40_state<Rate>(tile, first_pair + j), lut);
            acc = fmaf(w.x, tile_x[2 * j], acc);
            acc = fmaf(w.y, tile_x[2 * j + 1], acc);
        }
        tile += 32 * Rate;
    }
    return acc;
}

#if R40_MIXED_CODE_LOAD
__device__ __forceinline__ unsigned int r40_word_state(unsigned int first, unsigned int next, int shift) {
    const unsigned int hi = __byte_perm(first, 0u, 0x0123);
    const unsigned int lo = __byte_perm(next, 0u, 0x0123);
    return __funnelshift_l(lo, hi, shift) >> 16;
}

// At eight lanes per row, each lane owns one pair. Every warp spans four consecutive rows of one tile.
template <int Rate>
__device__ __forceinline__ float r40_dot_words(
    const unsigned char* codes, const unsigned int* lut, const float* x,
    int input_tiles, int row_tile, int row_local, int lane_in_row)
{
    constexpr int words_per_tile = 8 * Rate;
    constexpr int ahead = R40_MIXED_CODE_PREFETCH;
    const unsigned int* tile = reinterpret_cast<const unsigned int*>(codes)
        + static_cast<size_t>(row_tile) * input_tiles * words_per_tile;
    const float* pair_x = x + lane_in_row * 2;
#if R40_MIXED_CODE_LOAD == 2
    constexpr int words_per_warp = 2 * Rate;
    const int warp_lane = threadIdx.x & 31;
    const int bit = warp_lane * (2 * Rate);
    const int word = bit >> 5;
    const int load_at = (row_local / 4) * words_per_warp + warp_lane;
    // The extra word supplies the next warp's boundary bits, or the first word of the cyclic tile.
    const int load_word = load_at == words_per_tile ? 0 : load_at;
#else
    const int bit = (row_local * 8 + lane_in_row) * (2 * Rate);
    const int word = bit >> 5;
    const int next_word = (word + 1 == words_per_tile) ? 0 : word + 1;
#endif
    const int shift = bit & 31;
    float acc = 0.f;
    for (int ct = 0; ct < input_tiles; ct += ahead) {
        unsigned int packed[ahead];
#if R40_MIXED_CODE_LOAD == 1
        unsigned int next_packed[ahead];
#endif
        #pragma unroll
        for (int j = 0; j < ahead; ++j) {
            const unsigned int* t = tile + j * words_per_tile;
#if R40_MIXED_CODE_LOAD == 2
            packed[j] = warp_lane <= words_per_warp ? t[load_word] : 0u;
#else
            packed[j] = t[word];
            next_packed[j] = shift > 16 ? t[next_word] : 0u;
#endif
        }
        #pragma unroll
        for (int j = 0; j < ahead; ++j) {
#if R40_MIXED_CODE_LOAD == 2
            const unsigned int first = __shfl_sync(0xffffffffu, packed[j], word);
            const unsigned int next = __shfl_sync(0xffffffffu, packed[j], word + 1);
#else
            const unsigned int first = packed[j];
            const unsigned int next = next_packed[j];
#endif
            const float2 w = r40_pair(r40_word_state(first, next, shift), lut);
            acc = fmaf(w.x, pair_x[(ct + j) * 16], acc);
            acc = fmaf(w.y, pair_x[(ct + j) * 16 + 1], acc);
        }
        tile += ahead * words_per_tile;
    }
    return acc;
}
#endif

__device__ __forceinline__ void r40_gemv_projection(
    const unsigned char* __restrict__ rows, int row_bytes, int pool_slots,
    const int* __restrict__ slots, int off_map, int off_scale, int off_c2, int off_c3, int n2,
    const unsigned int* __restrict__ lut, const float* __restrict__ x, int x_stride,
    float* __restrict__ y, int height, int width, int pair, unsigned int* staging)
{
    constexpr int warps = R40_MIXED_WARPS;
    constexpr int lanes_per_row = R40_MIXED_LANES_PER_ROW;
    constexpr int rows_per_block = 32 * warps / lanes_per_row;
    float* xs = reinterpret_cast<float*>(staging + 1024);
    const int slot = slots[pair];
    float* dest = y + static_cast<size_t>(pair) * height;
    if (slot < 0 || slot >= pool_slots) {
        const int row = blockIdx.x * rows_per_block + threadIdx.x;
        if (threadIdx.x < rows_per_block && row < height) dest[row] = 0.f;
        return;
    }
    const float* input = x + static_cast<size_t>(pair) * x_stride;
#if R40_MIXED_CODE_LOAD
    const int first_row = blockIdx.x * rows_per_block;
    const int lut_begin = first_row >= n2 ? 512 : 0;
    const int lut_end = first_row + rows_per_block <= n2 || n2 == height ? 512 : 1024;
    for (int j = lut_begin + threadIdx.x; j < lut_end; j += blockDim.x) staging[j] = lut[j];
#else
    for (int j = threadIdx.x; j < 1024; j += blockDim.x) staging[j] = lut[j];
#endif
    for (int j = threadIdx.x; j < width; j += blockDim.x) xs[j] = input[j];
    __syncthreads();

    const int stored = blockIdx.x * rows_per_block + threadIdx.x / lanes_per_row;
    // A 16-row tile holds whole warps at each supported lane count.
    if (stored >= height) return;
    const int row_tile = stored / 16;
    const int row_local = stored % 16;
    const int lane_in_row = threadIdx.x % lanes_per_row;
    const unsigned char* base = rows + static_cast<size_t>(slot) * row_bytes;
    const int input_tiles = width / 16;
    const int k2_tiles = n2 / 16;
#if R40_MIXED_CODE_LOAD
    float acc = row_tile < k2_tiles
        ? r40_dot_words<2>(base + off_c2, staging, xs, input_tiles, row_tile, row_local, lane_in_row)
        : r40_dot_words<3>(base + off_c3, staging + 512, xs, input_tiles, row_tile - k2_tiles, row_local, lane_in_row);
#else
    float acc = row_tile < k2_tiles
        ? r40_dot<2, lanes_per_row>(base + off_c2, staging, xs, input_tiles, row_tile, row_local, lane_in_row)
        : r40_dot<3, lanes_per_row>(base + off_c3, staging + 512, xs, input_tiles, row_tile - k2_tiles, row_local, lane_in_row);
#endif
    #pragma unroll
    for (int distance = lanes_per_row / 2; distance > 0; distance /= 2)
        acc += __shfl_xor_sync(0xffffffffu, acc, distance);

    if (lane_in_row == 0) {
        const int original = reinterpret_cast<const short*>(base + off_map)[stored];
        const __half* scales = reinterpret_cast<const __half*>(base + off_scale);
        if (original >= 0 && original < height) dest[original] = acc * __half2float(scales[stored]);
    }
}

extern "C" __global__ void r40_qtip_dense_gemv(
    const unsigned char* __restrict__ rows, int row_bytes, int pool_slots,
    const int* __restrict__ slots, int off_map, int off_scale, int off_c2, int off_c3, int n2,
    const unsigned int* __restrict__ lut, const float* __restrict__ x, int x_stride,
    float* __restrict__ y, int height, int width)
{
    extern __shared__ unsigned int staging[];
    r40_gemv_projection(rows, row_bytes, pool_slots, slots, off_map, off_scale, off_c2, off_c3,
                        n2, lut, x, x_stride, y, height, width, blockIdx.y, staging);
}

extern "C" __global__ void r40_qtip_dense_gemv_pair(
    const unsigned char* __restrict__ rows, int row_bytes, int pool_slots,
    const int* __restrict__ slots, int height, int width, int pairs,
    int off_map_a, int off_scale_a, int off_c2_a, int off_c3_a, int n2_a,
    const unsigned int* __restrict__ lut_a, const float* __restrict__ x_a, int x_stride_a,
    float* __restrict__ y_a,
    int off_map_b, int off_scale_b, int off_c2_b, int off_c3_b, int n2_b,
    const unsigned int* __restrict__ lut_b, const float* __restrict__ x_b, int x_stride_b,
    float* __restrict__ y_b)
{
    extern __shared__ unsigned int staging[];
    // All threads in the block select the same projection and use its own activation and LUT.
    const bool second = blockIdx.y >= pairs;
    const int pair = blockIdx.y - (second ? pairs : 0);
    r40_gemv_projection(rows, row_bytes, pool_slots, slots,
        second ? off_map_b : off_map_a, second ? off_scale_b : off_scale_a,
        second ? off_c2_b : off_c2_a, second ? off_c3_b : off_c3_a,
        second ? n2_b : n2_a, second ? lut_b : lut_a,
        second ? x_b : x_a, second ? x_stride_b : x_stride_a,
        second ? y_b : y_a, height, width, pair, staging);
}
"""


def prepare_luts(luts, layout: ProjectionLayout, device):
    """Prepare one pair of shape [2, 512] packed lookup tables before capture."""
    import torch

    required = {rate for rate, rows in ((2, layout.n2), (3, layout.n3)) if rows}
    if set(luts) != required:
        raise ValueError("The HYB lookup tables must match the projection's tile schedule")
    tables = []
    for rate in (2, 3):
        if rate not in required:
            table = torch.zeros((512, 2), dtype=torch.float16, device=device)
        else:
            values = luts[rate]
            if isinstance(values, torch.Tensor):
                table = values.to(device=device, dtype=torch.float16)
            else:
                table = torch.tensor(values, device=device, dtype=torch.float16)
            if table.shape != (512, 2) or not bool(torch.isfinite(table).all()):
                raise ValueError("Each active HYB table must have shape [512, 2] and be finite")
        tables.append(table)
    return torch.stack(tables).contiguous().view(torch.int32).reshape(2, 512)


@lru_cache(maxsize=48)
def _compile_geometry(device_index: int, warps: int, lanes_per_row: int, paired: bool = False,
                      code_loading: tuple[str, int] = ("byte", 1)):
    import torch

    options = [] if warps == 4 else [f"-DR40_MIXED_WARPS={warps}"]
    if lanes_per_row != 2:
        options.append(f"-DR40_MIXED_LANES_PER_ROW={lanes_per_row}")
    mode, prefetch = code_loading
    if mode != "byte":
        options.extend((f"-DR40_MIXED_CODE_LOAD={('byte', 'word', 'warp').index(mode)}",
                        f"-DR40_MIXED_CODE_PREFETCH={prefetch}"))
    with torch.cuda.device(device_index):
        name = PAIRED_KERNEL if paired else KERNEL
        return torch.cuda._compile_kernel(NVRTC_SOURCE, name, nvcc_options=options)


def _compile(device_index: int, warps: int):
    return _compile_geometry(device_index, warps, _mixed_lanes_per_row(), code_loading=mixed_code_loading())


def _compile_pair(device_index: int, warps: int):
    return _compile_geometry(device_index, warps, _mixed_lanes_per_row(), paired=True,
                             code_loading=mixed_code_loading())


def precompile(device) -> None:
    """Compile on the selected CUDA device outside a graph capture."""
    import torch

    warps = _mixed_warps()
    mode, _ = mixed_code_loading()
    lanes = _mixed_lanes_per_row()
    paired = mixed_fuse_gu()
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        if mode != "byte":
            _compile_geometry(index, warps, lanes)
            if paired:
                _compile_geometry(index, warps, lanes, paired=True)
        _compile(index, warps)
        if paired:
            _compile_pair(index, warps)


def _needs_byte_reader(rows, *layouts: ProjectionLayout) -> bool:
    mode, prefetch = mixed_code_loading()
    return mode != "byte" and (rows.data_ptr() % 4 != 0 or any(
        (layout.row_bytes | layout.c2_offset | layout.c3_offset) % 4 != 0
        or (layout.in_features // 16) % prefetch != 0 for layout in layouts
    ))


def _output(rows, slots, layout, lut_u32, x_rot, out):
    import torch

    if slots.ndim != 1:
        raise ValueError("slots must be one-dimensional")
    pairs = slots.numel()
    if (not rows.is_cuda or rows.ndim != 2 or rows.shape[1] != layout.row_bytes or pairs > 65535
            or lut_u32.shape != (2, 512) or x_rot.ndim != 2 or x_rot.shape[1] != layout.in_features
            or x_rot.shape[0] not in (1, pairs)):
        raise ValueError("Invalid R40 pool, slot, lookup table, or input shape")

    if out is None:
        out = torch.empty((pairs, layout.out_features), dtype=torch.float32, device=rows.device)
    elif out.shape != (pairs, layout.out_features):
        raise ValueError("Unexpected output shape")
    for tensor, dtype in ((rows, torch.uint8), (slots, torch.int32), (lut_u32, torch.int32),
                          (x_rot, torch.float32), (out, torch.float32)):
        if tensor.device != rows.device or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("R40 tensors must be contiguous with their expected dtype on the pool device")
    if pairs and out.untyped_storage().data_ptr() in {
        tensor.untyped_storage().data_ptr() for tensor in (rows, slots, lut_u32, x_rot)
    }:
        raise ValueError("R40 output may not alias an input")
    return out


def _projection_args(layout, lut_u32, x_rot, out):
    return [layout.map_offset, layout.scale_offset, layout.c2_offset, layout.c3_offset, layout.n2,
            lut_u32, x_rot, layout.in_features if x_rot.shape[0] != 1 else 0, out]


def dense_gemv(rows, slots, layout: ProjectionLayout, lut_u32, x_rot, out=None):
    """Decode K2/K3 codes directly from the pool and return dense FP32 outputs.

    Negative and out-of-range slots return zero. Trusted archive rows have a
    complete stored-to-original row permutation. The output may be preallocated
    for capture. Keep the codebook and input on the same device as the pool.
    R40_MIXED_WARPS selects 4, 8, or 16 warps per block. R40_MIXED_LANES_PER_ROW
    selects 2, 4, or 8 lanes per row. Four and eight lanes change FP32 summation order.
    At eight lanes, R40_MIXED_CODE_LOAD can select word or warp packed code loads.
    The byte reader handles layouts that cannot use aligned loads or whole load-ahead blocks.
    """
    import torch

    out = _output(rows, slots, layout, lut_u32, x_rot, out)
    pairs = slots.numel()
    if not pairs:
        return out
    height, width = layout.out_features, layout.in_features
    warps = _mixed_warps()
    lanes = _mixed_lanes_per_row()
    rows_per_block = 32 * warps // lanes
    gx = (height + rows_per_block - 1) // rows_per_block
    with torch.cuda.device(rows.device):
        if _needs_byte_reader(rows, layout):
            kern = _compile_geometry(rows.device.index, warps, lanes)
        else:
            kern = _compile(rows.device.index, warps)
        kern(grid=(gx, pairs, 1), block=(32 * warps, 1, 1), shared_mem=(1024 + width) * 4,
             args=[rows, layout.row_bytes, rows.shape[0], slots,
                   *_projection_args(layout, lut_u32, x_rot, out), height, width])
    return out


def dense_gemv_pair(rows, slots, gate, up):
    """Compute two same-shape projections in one launch from (layout, LUT, activation) tuples."""
    import torch

    lg, lu = gate[0], up[0]
    height, width = lg.out_features, lg.in_features
    pairs = slots.numel()
    if pairs > 65535 // 2 or (lu.out_features, lu.in_features) != (height, width):
        raise ValueError("The paired R40 GEMV requires matching projections and at most 32,767 pairs")
    g = _output(rows, slots, *gate, out=None)
    u = _output(rows, slots, *up, out=None)
    if pairs:
        warps = _mixed_warps()
        lanes = _mixed_lanes_per_row()
        rows_per_block = 32 * warps // lanes
        gx = (height + rows_per_block - 1) // rows_per_block
        with torch.cuda.device(rows.device):
            if _needs_byte_reader(rows, lg, lu):
                kernel = _compile_geometry(rows.device.index, warps, lanes, paired=True)
            else:
                kernel = _compile_pair(rows.device.index, warps)
            kernel(grid=(gx, 2 * pairs, 1), block=(32 * warps, 1, 1), shared_mem=(1024 + width) * 4,
                   args=[rows, lg.row_bytes, rows.shape[0], slots, height, width, pairs,
                         *_projection_args(*gate, g), *_projection_args(*up, u)])
    return g, u


def dense_gemv_reference(rows, slots, layout: ProjectionLayout, luts, x_rot) -> np.ndarray:
    """CPU oracle that unpacks one stored 16-row tile at a time."""
    rows = np.asarray(rows)
    slots = np.asarray(slots)
    x_rot = np.asarray(x_rot, dtype=np.float32)
    if (rows.dtype != np.uint8 or rows.ndim != 2 or rows.shape[1] != layout.row_bytes or slots.ndim != 1
            or not np.issubdtype(slots.dtype, np.integer) or x_rot.ndim != 2
            or x_rot.shape[1] != layout.in_features or x_rot.shape[0] not in (1, len(slots))):
        raise ValueError("Invalid reference pool, slots, or rotated input")
    height, width = layout.out_features, layout.in_features
    groups = [group for group in ((2, 0, layout.n2, layout.c2_offset),
                                  (3, layout.n2, height, layout.c3_offset)) if group[1] < group[2]]
    if set(luts) != {group[0] for group in groups}:
        raise ValueError("The reference lookup tables must match the tile schedule")
    lookup = {k: eval_hyb_all_states(luts[k]) for k, *_ in groups}
    out = np.zeros((len(slots), height), dtype=np.float32)
    expected_map = np.arange(height)
    input_tiles = width // 16
    for pair, slot in enumerate(slots):
        if not 0 <= slot < len(rows):
            continue
        row = rows[slot]
        row_map = row[layout.map_offset:layout.map_offset + height * 2].view("<i2")
        scale = row[layout.scale_offset:layout.scale_offset + height * 2].view("<f2").astype(np.float32)
        if not np.array_equal(np.sort(row_map), expected_map) or not np.isfinite(scale).all():
            raise ValueError("Invalid stored row map or scale")
        x = x_rot[0 if x_rot.shape[0] == 1 else pair]
        for k, first, end, offset in groups:
            tile_bytes = 32 * k
            row_tile_bytes = input_tiles * tile_bytes
            for start in range(first, end, 16):
                begin = offset + ((start - first) // 16) * row_tile_bytes
                block = row[begin:begin + row_tile_bytes].reshape(input_tiles, tile_bytes)
                states = unpack_tailbite_l16(block, 128, 2 * k)
                weights = lookup[k][states].reshape(input_tiles, 16, 16).transpose(1, 0, 2).reshape(16, width)
                dest = slice(start, start + 16)
                out[pair, row_map[dest]] = (weights @ x) * scale[dest]
    return out
