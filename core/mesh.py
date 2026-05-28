from dataclasses import dataclass

import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    face_normals: np.ndarray | None = None
    vertex_normals: np.ndarray | None = None

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float32)
        self.faces = np.asarray(self.faces, dtype=np.uint32)

        if self.face_normals is None:
            self.face_normals = self.compute_face_normals()
        else:
            self.face_normals = np.asarray(self.face_normals, dtype=np.float32)

        if self.vertex_normals is None:
            self.vertex_normals = self.compute_vertex_normals()
        else:
            self.vertex_normals = np.asarray(self.vertex_normals, dtype=np.float32)

    def compute_face_normals(self) -> np.ndarray:
        triangles = self.vertices[self.faces]

        v0 = triangles[:, 0]
        v1 = triangles[:, 1]
        v2 = triangles[:, 2]

        normals = np.cross(v1 - v0, v2 - v0)

        lengths = np.linalg.norm(normals, axis=1)
        lengths[lengths == 0] = 1.0

        normals = normals / lengths[:, None]

        return normals.astype(np.float32)

    def compute_vertex_normals(self) -> np.ndarray:
        vertex_normals = np.zeros_like(self.vertices, dtype=np.float32)

        triangles = self.vertices[self.faces]

        v0 = triangles[:, 0]
        v1 = triangles[:, 1]
        v2 = triangles[:, 2]

        face_normals = np.cross(v1 - v0, v2 - v0).astype(np.float32)

        np.add.at(vertex_normals, self.faces[:, 0], face_normals)
        np.add.at(vertex_normals, self.faces[:, 1], face_normals)
        np.add.at(vertex_normals, self.faces[:, 2], face_normals)

        lengths = np.linalg.norm(vertex_normals, axis=1)
        lengths[lengths == 0] = 1.0

        vertex_normals = vertex_normals / lengths[:, None]

        return vertex_normals.astype(np.float32)

    def normalized_copy(self) -> "Mesh":
        vertices = self.vertices.copy()

        min_corner = vertices.min(axis=0)
        max_corner = vertices.max(axis=0)

        center = (min_corner + max_corner) / 2.0
        size = np.max(max_corner - min_corner)

        if size == 0:
            size = 1.0

        vertices = (vertices - center) / size * 2.0

        return Mesh(
            vertices=vertices,
            faces=self.faces.copy(),
        )

    @property
    def triangle_count(self) -> int:
        return len(self.faces)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)