"""CPU reference for the R39 HYB hash and collar tail-biting algorithm."""

import numpy as np


_STATES = 1 << 16


def eval_hyb_all_states(lut_fp16) -> np.ndarray:
    """Evaluate the R39 HYB-mul1 hash as [state, pair component]."""
    lut = np.asarray(lut_fp16, dtype=np.float16)
    if lut.shape != (512, 2) or not np.isfinite(lut).all():
        raise ValueError("HYB codebook must be a finite 512 × 2 FP16 table")
    states = np.arange(_STATES, dtype=np.uint32)
    hashed = np.uint32(34038481) * states + np.uint32(76625530)
    # Use the wire signs directly, including the sign bit of a zero value.
    pairs = lut[(hashed >> 17) & 511].copy()
    pairs.view(np.uint16)[:, 0] ^= (hashed & 0x8000).astype(np.uint16)
    pairs.view(np.uint16)[:, 1] ^= ((hashed >> 16) & 0x8000).astype(np.uint16)
    return pairs.astype(np.float32)


def _viterbi_row(
    values: np.ndarray,
    pairs: np.ndarray,
    step_bits: int,
    weights: np.ndarray | None,
    seam: int = -1,
) -> np.ndarray:
    """Minimize weighted squared error exactly for fixed end points in FP32."""
    steps = values.shape[0]
    branches = 1 << step_bits
    groups = _STATES // branches
    group_ids = np.arange(groups)
    successor_groups = np.arange(_STATES) >> step_bits
    # States whose low (16 - step_bits) bits agree share all successors.
    # Each step therefore needs one uint8 predecessor choice per group.
    back = np.empty((steps, groups), dtype=np.uint8)
    costs = np.zeros(_STATES, dtype=np.float32)
    if seam >= 0:
        costs.fill(np.inf)
        costs[seam] = 0

    for m, (x0, x1) in enumerate(values):
        per_group = costs.reshape(branches, groups)
        best = per_group.argmin(axis=0)
        predecessor_costs = per_group[best, group_ids]
        back[m] = best
        distortion = np.square(x0 - pairs[:, 0]) + np.square(x1 - pairs[:, 1])
        if weights is not None:
            distortion *= weights[m]
        costs = predecessor_costs[successor_groups] + distortion

    state = int(costs.argmin()) if seam < 0 else seam
    if not np.isfinite(costs[state]):
        raise ValueError("No finite Viterbi path for the selected seam")
    path = np.empty(steps, dtype=np.int32)
    for m in range(steps - 1, -1, -1):
        path[m] = state
        group = state >> step_bits
        state = (int(back[m, group]) * groups) | group
    if seam >= 0 and state != seam:
        raise RuntimeError("Pinned Viterbi path did not close")
    return path


def viterbi_hyb_tailbite_reference(X, hyb_lut_fp16, k=3, row_w=None, collar_steps=16) -> np.ndarray:
    """Return closed paths for FP32 values shaped [rows, 2 * steps].

    This follows R39's two-pass policy: choose one seam per row from an
    unconstrained Viterbi run over a small collar, then solve the full path
    with that seam fixed at both ends. It does not search all 65,536 seams.
    Backpointer memory is O(steps × 2**(16 - 2*k)) for one row at a time.
    """
    if k not in (1, 2, 3):
        raise ValueError("HYB supports K1, K2, and K3")
    step_bits = 2 * k
    values = np.asarray(X, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] % 2:
        raise ValueError("Expected X with shape [rows, 2 * steps]")
    rows, columns = values.shape
    steps = columns // 2
    if steps * step_bits < 16:
        raise ValueError("The sequence is shorter than the L16 trellis memory")
    if not isinstance(collar_steps, int) or collar_steps <= 0:
        raise ValueError("collar_steps must be a positive integer")
    if not np.isfinite(values).all():
        raise ValueError("Viterbi inputs must be finite")
    if row_w is not None:
        row_w = np.asarray(row_w, dtype=np.float32)
        if row_w.shape != (rows, steps) or not np.isfinite(row_w).all() or (row_w < 0).any():
            raise ValueError("Expected finite nonnegative row_w with shape [rows, steps]")

    pairs = eval_hyb_all_states(hyb_lut_fp16)
    collar = min(collar_steps, steps // 2)
    states = np.empty((rows, steps), dtype=np.int32)
    with np.errstate(over="raise", invalid="raise"):
        for r in range(rows):
            row = values[r].reshape(steps, 2)
            weights = None if row_w is None else row_w[r]
            wrapped = np.concatenate((row[-collar:], row[:collar]))
            wrapped_w = None if weights is None else np.concatenate((weights[-collar:], weights[:collar]))
            initial = _viterbi_row(wrapped, pairs, step_bits, wrapped_w)
            states[r] = _viterbi_row(row, pairs, step_bits, weights, int(initial[collar - 1]))
    return states
