from typing import Sequence

import numpy as np


def build_action_chunks(
    actions: Sequence[np.ndarray],
    dones: Sequence[bool],
    chunk_size: int,
) -> np.ndarray:
    """Build fixed-size future action chunks without crossing episode boundaries."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least one")

    actions = np.asarray(actions)
    dones = np.asarray(dones, dtype=bool)
    if actions.ndim < 2:
        raise ValueError("actions must have shape (num_steps, action_dim...)")
    if len(actions) != len(dones):
        raise ValueError("actions and dones must contain the same number of steps")
    if len(actions) == 0:
        return np.empty((0, chunk_size, *actions.shape[1:]), dtype=actions.dtype)

    chunks = np.empty(
        (len(actions), chunk_size, *actions.shape[1:]), dtype=actions.dtype
    )
    for start in range(len(actions)):
        cursor = start
        for offset in range(chunk_size):
            chunks[start, offset] = actions[cursor]
            if not dones[cursor] and cursor + 1 < len(actions):
                cursor += 1
    return chunks
