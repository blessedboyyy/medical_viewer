from dataclasses import dataclass, field

import numpy as np

from OpenGL.GL import glMultMatrixf, glTranslatef
from OpenGL.GLU import gluPerspective


def rotation_matrix(axis: str, angle_deg: float) -> np.ndarray:
    angle = np.radians(angle_deg)
    c = np.cos(angle)
    s = np.sin(angle)

    matrix = np.eye(4, dtype=np.float32)

    if axis == "x":
        matrix[1, 1] = c
        matrix[1, 2] = -s
        matrix[2, 1] = s
        matrix[2, 2] = c

    elif axis == "y":
        matrix[0, 0] = c
        matrix[0, 2] = s
        matrix[2, 0] = -s
        matrix[2, 2] = c

    elif axis == "z":
        matrix[0, 0] = c
        matrix[0, 1] = -s
        matrix[1, 0] = s
        matrix[1, 1] = c

    else:
        raise ValueError(f"Unknown rotation axis: {axis}")

    return matrix


@dataclass
class Camera:
    orientation: np.ndarray = field(
        default_factory=lambda: np.eye(4, dtype=np.float32)
    )

    distance: float = 5.0
    pan_x: float = 0.0
    pan_y: float = 0.0

    fov: float = 45.0
    near: float = 0.1
    far: float = 100.0

    min_distance: float = 1.0
    max_distance: float = 50.0

    orbit_sensitivity: float = 0.5
    pan_sensitivity: float = 0.01

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.orientation = np.eye(4, dtype=np.float32)

        self.orientation = rotation_matrix("y", -30.0) @ self.orientation
        self.orientation = rotation_matrix("x", 20.0) @ self.orientation

        self.distance = 5.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def apply_projection(self, width: int, height: int):
        if height == 0:
            height = 1

        aspect = width / height
        gluPerspective(self.fov, aspect, self.near, self.far)

    def apply_view(self):
        glTranslatef(self.pan_x, self.pan_y, -self.distance)
        glMultMatrixf(self.orientation.T)

    def orbit(self, dx: float, dy: float):
        yaw = rotation_matrix("y", dx * self.orbit_sensitivity)
        pitch = rotation_matrix("x", dy * self.orbit_sensitivity)
        self.orientation = yaw @ pitch @ self.orientation

    def pan(self, dx: float, dy: float):
        self.pan_x += dx * self.pan_sensitivity
        self.pan_y += dy * self.pan_sensitivity

    def zoom(self, wheel_delta: int):
        if wheel_delta > 0:
            self.distance *= 0.9
        else:
            self.distance *= 1.1

        self.distance = max(
            self.min_distance,
            min(self.max_distance, self.distance)
        )