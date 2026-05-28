import numpy as np
from stl import mesh as stl_mesh

from core.mesh import Mesh


def load_stl(path: str) -> Mesh:
    stl_data = stl_mesh.Mesh.from_file(path)

    triangles = np.asarray(stl_data.vectors, dtype=np.float32)

    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.uint32).reshape(-1, 3)

    loaded_mesh = Mesh(vertices=vertices, faces=faces)

    return loaded_mesh.normalized_copy()