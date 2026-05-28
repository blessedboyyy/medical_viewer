import numpy as np

from core.mesh import Mesh


CORNER_OFFSETS_ZYX = np.array(
    [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 1],
        [0, 1, 0],
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 1],
        [1, 1, 0], 
    ],
    dtype=np.int32,
)


EDGE_TO_CORNERS = np.array(
    [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ],
    dtype=np.int32,
)


def _load_classic_tri_table() -> np.ndarray:
    try:
        from skimage.measure import _marching_cubes_lewiner as mcl
        from skimage.measure import _marching_cubes_lewiner_luts as mcluts

        return mcl._to_array(mcluts.CASESCLASSIC).astype(np.int16)

    except Exception as error:
        raise RuntimeError(
            "Cannot load classic Marching Cubes lookup table. "
            "Check that scikit-image is installed."
        ) from error


TRI_TABLE = _load_classic_tri_table()


def _interpolate_vertex(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: float,
    v1: float,
    level: float,
) -> np.ndarray:
    denominator = v1 - v0

    if abs(denominator) < 1e-12:
        t = 0.5
    else:
        t = (level - v0) / denominator

    t = max(0.0, min(1.0, float(t)))

    return p0 + t * (p1 - p0)


def _global_edge_key(
    base_zyx: tuple[int, int, int],
    edge_id: int,
    step_size: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    c0, c1 = EDGE_TO_CORNERS[edge_id]

    p0 = (
        base_zyx[0] + int(CORNER_OFFSETS_ZYX[c0][0]) * step_size,
        base_zyx[1] + int(CORNER_OFFSETS_ZYX[c0][1]) * step_size,
        base_zyx[2] + int(CORNER_OFFSETS_ZYX[c0][2]) * step_size,
    )

    p1 = (
        base_zyx[0] + int(CORNER_OFFSETS_ZYX[c1][0]) * step_size,
        base_zyx[1] + int(CORNER_OFFSETS_ZYX[c1][1]) * step_size,
        base_zyx[2] + int(CORNER_OFFSETS_ZYX[c1][2]) * step_size,
    )

    if p0 <= p1:
        return p0, p1

    return p1, p0


def marching_cubes_manual(
    volume: np.ndarray,
    level: float,
    spacing: tuple[float, float, float],
    step_size: int = 1,
) -> Mesh:
    if volume.ndim != 3:
        raise ValueError("Volume must be a 3D array with shape (Z, Y, X).")

    if step_size < 1:
        raise ValueError("step_size must be >= 1.")

    volume = volume.astype(np.float32, copy=False)

    z_size, y_size, x_size = volume.shape

    if z_size <= step_size or y_size <= step_size or x_size <= step_size:
        raise ValueError("Volume is too small for selected step_size.")

    z_spacing, y_spacing, x_spacing = spacing

    corner_volumes = []

    for dz, dy, dx in CORNER_OFFSETS_ZYX:
        corner = volume[
            dz * step_size : z_size - (1 - dz) * step_size : step_size,
            dy * step_size : y_size - (1 - dy) * step_size : step_size,
            dx * step_size : x_size - (1 - dx) * step_size : step_size,
        ]
        corner_volumes.append(corner)

    cube_shape = corner_volumes[0].shape

    cube_indices = np.zeros(cube_shape, dtype=np.uint8)

    for corner_id, corner_values in enumerate(corner_volumes):
        cube_indices |= ((corner_values < level).astype(np.uint8) << corner_id)

    active_mask = (cube_indices != 0) & (cube_indices != 255)
    active_cubes = np.argwhere(active_mask)

    if len(active_cubes) == 0:
        raise ValueError("No active cubes found. Try another isosurface level.")

    spacing_xyz = np.array(
        [x_spacing, y_spacing, z_spacing],
        dtype=np.float32,
    )

    corner_offsets_xyz = (
        CORNER_OFFSETS_ZYX[:, [2, 1, 0]].astype(np.float32)
        * float(step_size)
        * spacing_xyz
    )

    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []

    edge_vertex_cache: dict[
        tuple[tuple[int, int, int], tuple[int, int, int]],
        int
    ] = {}

    for iz, iy, ix in active_cubes:
        cube_index = int(cube_indices[iz, iy, ix])
        tri_edges = TRI_TABLE[cube_index]

        base_zyx = (
            int(iz) * step_size,
            int(iy) * step_size,
            int(ix) * step_size,
        )

        base_xyz = np.array(
            [
                base_zyx[2] * x_spacing,
                base_zyx[1] * y_spacing,
                base_zyx[0] * z_spacing,
            ],
            dtype=np.float32,
        )

        corner_positions = base_xyz + corner_offsets_xyz

        corner_values = np.array(
            [
                float(corner_volumes[corner_id][iz, iy, ix])
                for corner_id in range(8)
            ],
            dtype=np.float32,
        )

        local_edge_vertex_indices: dict[int, int] = {}

        for edge_id in tri_edges:
            if edge_id < 0:
                break

            edge_id = int(edge_id)

            if edge_id in local_edge_vertex_indices:
                continue

            edge_key = _global_edge_key(base_zyx, edge_id, step_size)

            cached_index = edge_vertex_cache.get(edge_key)

            if cached_index is not None:
                local_edge_vertex_indices[edge_id] = cached_index
                continue

            c0, c1 = EDGE_TO_CORNERS[edge_id]

            point = _interpolate_vertex(
                p0=corner_positions[c0],
                p1=corner_positions[c1],
                v0=float(corner_values[c0]),
                v1=float(corner_values[c1]),
                level=level,
            )

            vertex_index = len(vertices)
            vertices.append(point)

            edge_vertex_cache[edge_key] = vertex_index
            local_edge_vertex_indices[edge_id] = vertex_index

        for triangle_start in range(0, 16, 3):
            edge_0 = tri_edges[triangle_start]

            if edge_0 < 0:
                break

            edge_1 = tri_edges[triangle_start + 1]
            edge_2 = tri_edges[triangle_start + 2]

            try:
                face = [
                    local_edge_vertex_indices[int(edge_0)],
                    local_edge_vertex_indices[int(edge_1)],
                    local_edge_vertex_indices[int(edge_2)],
                ]
            except KeyError:
                continue

            if len(set(face)) == 3:
                faces.append(face)

    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Marching Cubes produced empty mesh.")

    vertices_array = np.asarray(vertices, dtype=np.float32)
    faces_array = np.asarray(faces, dtype=np.uint32)

    mesh = Mesh(
        vertices=vertices_array,
        faces=faces_array,
    )

    return mesh.normalized_copy()