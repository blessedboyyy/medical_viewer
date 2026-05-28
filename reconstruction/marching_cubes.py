import numpy as np
from skimage.measure import marching_cubes as skimage_marching_cubes

from core.mesh import Mesh
from reconstruction.marching_cubes_simple import marching_cubes_manual
from reconstruction.volume_preprocessing import (
    gaussian_smooth,
    threshold_mask,
    remove_small_components,
    keep_largest_component,
)


def _mesh_from_skimage_result(verts_zyx, faces) -> Mesh:
    vertices_xyz = verts_zyx[:, [2, 1, 0]].astype(np.float32)
    faces = faces.astype(np.uint32)

    mesh = Mesh(
        vertices=vertices_xyz,
        faces=faces,
    )

    return mesh.normalized_copy()


def marching_cubes_skimage(
    volume: np.ndarray,
    level: float,
    spacing: tuple[float, float, float],
    step_size: int = 1,
) -> Mesh:
    verts_zyx, faces, _, _ = skimage_marching_cubes(
        volume=volume,
        level=level,
        spacing=spacing,
        step_size=step_size,
        allow_degenerate=False,
    )

    return _mesh_from_skimage_result(verts_zyx, faces)


def run_marching_cubes(
    volume: np.ndarray,
    level: float,
    spacing: tuple[float, float, float],
    step_size: int,
    backend: str,
) -> Mesh:
    if backend == "manual":
        return marching_cubes_manual(
            volume=volume,
            level=level,
            spacing=spacing,
            step_size=step_size,
        )

    if backend == "skimage":
        return marching_cubes_skimage(
            volume=volume,
            level=level,
            spacing=spacing,
            step_size=step_size,
        )

    raise ValueError(f"Unknown Marching Cubes backend: {backend}")


def volume_to_mesh(
    volume: np.ndarray,
    spacing: tuple[float, float, float],
    level: float,
    step_size: int = 1,
    smoothing_sigma: float = 0.0,
    mode: str = "raw",
    min_component_voxels: int = 0,
    keep_largest_only: bool = False,
    backend: str = "manual",
) -> Mesh:
    volume_min = float(np.min(volume))
    volume_max = float(np.max(volume))

    if not (volume_min < level < volume_max):
        raise ValueError(
            f"Level must be inside volume intensity range: "
            f"{volume_min:.2f} < level < {volume_max:.2f}"
        )

    work_volume = volume.astype(np.float32, copy=False)

    if smoothing_sigma > 0:
        work_volume = gaussian_smooth(work_volume, smoothing_sigma)

    if mode == "raw":
        return run_marching_cubes(
            volume=work_volume,
            level=level,
            spacing=spacing,
            step_size=step_size,
            backend=backend,
        )

    if mode == "mask":
        mask = threshold_mask(work_volume, level)

        mask = remove_small_components(
            mask=mask,
            min_voxels=min_component_voxels,
        )

        if keep_largest_only:
            mask = keep_largest_component(mask)

        if not np.any(mask):
            raise ValueError(
                "Mask is empty after thresholding/component filtering. "
                "Try lower level, lower min_component_voxels, or disable keep_largest_only."
            )

        mask_volume = mask.astype(np.float32)

        return run_marching_cubes(
            volume=mask_volume,
            level=0.5,
            spacing=spacing,
            step_size=step_size,
            backend=backend,
        )

    raise ValueError(f"Unknown reconstruction mode: {mode}")