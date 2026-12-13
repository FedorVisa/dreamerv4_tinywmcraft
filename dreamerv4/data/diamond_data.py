"""Exact offline inventory readout for the sampling ablation."""
import numpy as np

ITEMS = ('wood', 'stone', 'coal', 'iron', 'diamond', 'wood_pickaxe', 'stone_pickaxe', 'iron_pickaxe')
SLOTS = np.array([5, 6, 7, 8, 9, 10, 11, 12])

def rgb_slots(frames, xp):
    return (frames[..., 49:, :, :].reshape(*frames.shape[:-3], 2, 7, 9, 7, 3)
            .swapaxes(-4, -3).reshape(*frames.shape[:-3], 18, 147)[..., SLOTS, :])


def read_exact(frames, template):
    """Use just digit pixels for lookup, then validate the entire original patch."""
    expected = template.astype(np.uint8)
    sample = np.arange(147).reshape(7, 7, 3)[2:6, 2:6].ravel()
    result = np.empty((*frames.shape[:2], len(SLOTS)), np.int8)
    exact_count = np.zeros(len(SLOTS), np.int64)
    for lo in range(0, len(frames), 12):
        x = rgb_slots(frames[lo:lo+12], np)
        digits = (x[..., None, sample].astype(np.int16) -
                  expected[:, :, sample].astype(np.int16))
        value = np.abs(digits).sum(-1, dtype=np.int16).argmin(-1)
        match = (x == expected[np.arange(len(SLOTS)), value]).all(-1)
        result[lo:lo+len(x)] = np.where(match, value, -1)
        exact_count += match.sum((0, 1))
    return result, exact_count
