"""Circular L16 bitstreams compatible with the R39 exponent-free tile layout."""

import numpy as np


def _array_module(value):
    if isinstance(value, np.ndarray):
        return np

    import torch

    if not isinstance(value, torch.Tensor):
        raise TypeError("Expected a NumPy array or a PyTorch tensor")
    return torch


def _tile_bytes(steps: int, step_bits: int) -> int:
    if step_bits not in (2, 4, 6):
        raise ValueError("L16 HYB supports 2, 4, or 6 bits per pair")
    total_bits = steps * step_bits
    if total_bits < 16 or total_bits % 8:
        raise ValueError("Each tile must contain at least 16 bits and be byte-aligned")
    return total_bits // 8


def pack_tailbite_l16(states, step_bits: int, *, validate: bool = True):
    """Pack 16-bit states on the last axis, returning bytes on the same device.

    Every state is a 16-bit window into the circular bitstream. Adjacent
    windows overlap by (16 - step_bits) bits, so the high bits of each state
    supply one consecutive, non-overlapping piece of the stream. This also
    works when the step size does not divide the state size (K3).
    """
    xp = _array_module(states)
    if states.ndim < 1:
        raise ValueError("The state sequence needs a last axis")
    rb = _tile_bytes(states.shape[-1], step_bits)
    if xp is np:
        if not np.issubdtype(states.dtype, np.integer):
            raise TypeError("Trellis states must have integer dtype")
        if validate and np.any((states < 0) | (states > 0xFFFF)):
            raise ValueError("Trellis state exceeds 16 bits")
        work = states.astype(np.int32, copy=False)
    else:
        if states.is_floating_point() or states.is_complex() or states.dtype == xp.bool:
            raise TypeError("Trellis states must have integer dtype")
        # Torch lacks some unsigned integer comparisons. int64 also avoids
        # wrapping invalid values into a seemingly valid state on conversion.
        work = states.to(xp.int64)
        if validate and bool(((work < 0) | (work > 0xFFFF)).any()):
            raise ValueError("Trellis state exceeds 16 bits")

    if validate:
        overlap_mask = (1 << (16 - step_bits)) - 1
        next_state = xp.roll(work, -1, -1)
        if bool(((work & overlap_mask) != (next_state >> step_bits)).any()):
            raise ValueError("Invalid circular trellis transition")

    symbols = work >> (16 - step_bits)
    if step_bits == 2:
        packed = (
            (symbols[..., 0::4] << 6)
            | (symbols[..., 1::4] << 4)
            | (symbols[..., 2::4] << 2)
            | symbols[..., 3::4]
        )
    elif step_bits == 4:
        packed = (symbols[..., 0::2] << 4) | symbols[..., 1::2]
    else:
        a, b, c, d = (symbols[..., i::4] for i in range(4))
        bytes_per_group = ((a << 2) | (b >> 4), ((b & 15) << 4) | (c >> 2), ((c & 3) << 6) | d)
        packed = xp.stack(bytes_per_group, -1).reshape(*states.shape[:-1], rb)

    if xp is np:
        return packed.astype(np.uint8, copy=False)
    return packed.to(xp.uint8)


def unpack_tailbite_l16(packed, M: int, step_bits: int):
    """Read M circular 16-bit windows, including those crossing the seam."""
    rb = _tile_bytes(M, step_bits)
    xp = _array_module(packed)
    if packed.ndim < 1 or packed.shape[-1] != rb:
        raise ValueError(f"Expected {rb} bytes on the last axis")
    if packed.dtype != xp.uint8:
        raise TypeError("Packed trellis bytes must have uint8 dtype")
    if xp is np:
        stream = packed.astype(np.int32)
        bit_pos = np.arange(M, dtype=np.int64) * step_bits
    else:
        stream = packed.to(xp.int32)
        bit_pos = xp.arange(M, dtype=xp.int64, device=packed.device) * step_bits

    b0 = bit_pos >> 3
    b1 = (b0 + 1) % rb
    b2 = (b0 + 2) % rb
    # Unlike the R39 mask, modulo is correct for non-power-of-two tile lengths.
    w24 = (stream[..., b0] << 16) | (stream[..., b1] << 8) | stream[..., b2]
    states = (w24 >> (8 - (bit_pos & 7))) & 0xFFFF
    if xp is np:
        return states.astype(np.int32, copy=False)
    return states.to(xp.int32)
