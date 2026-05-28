import numpy as np
from scipy import ndimage as ndi


def gaussian_smooth(volume: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return volume

    return ndi.gaussian_filter(volume, sigma=sigma).astype(np.float32)


def threshold_mask(volume: np.ndarray, level: float) -> np.ndarray:
    return volume >= level


def remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    if min_voxels <= 0:
        return mask

    structure = np.ones((3, 3, 3), dtype=bool)
    labels, component_count = ndi.label(mask, structure=structure)

    if component_count == 0:
        return mask

    sizes = np.bincount(labels.ravel())

    keep = sizes >= min_voxels
    keep[0] = False

    return keep[labels]


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    structure = np.ones((3, 3, 3), dtype=bool)
    labels, component_count = ndi.label(mask, structure=structure)

    if component_count == 0:
        return mask

    sizes = np.bincount(labels.ravel())

    sizes[0] = 0

    largest_label = int(np.argmax(sizes))

    if largest_label == 0:
        return mask

    return labels == largest_label