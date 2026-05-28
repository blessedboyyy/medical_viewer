import ctypes
import time

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from OpenGL.GL import *
from OpenGL.GLU import *
from core.camera import Camera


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


class GLWidget(QOpenGLWidget):
    def __init__(self):
        super().__init__()

        self.mesh = None
        self.mesh_dirty = False
        self.gl_initialized = False

        self.vertex_vbo = 0
        self.normal_vbo = 0
        self.index_vbo = 0

        self.render_vertex_count = 0
        self.render_index_count = 0

        self.last_upload_seconds = None

        self.camera = Camera()

        self.last_mouse_pos = None

        self.reset_view()

    def set_mesh(self, mesh):
        self.mesh = mesh
        self.last_upload_seconds = None

        self.reset_view()

        if self.gl_initialized:
            self.makeCurrent()

            start = time.perf_counter()
            self.upload_mesh_to_gpu()
            self.last_upload_seconds = time.perf_counter() - start

            self.doneCurrent()
            self.mesh_dirty = False
        else:
            self.mesh_dirty = True

        self.update()
        return self.last_upload_seconds

    def reset_view(self):
        self.camera.reset()

    @property
    def gpu_buffer_size_mb(self) -> float:
        vertex_bytes = self.render_vertex_count * 3 * 4
        normal_bytes = self.render_vertex_count * 3 * 4
        index_bytes = self.render_index_count * 4

        bytes_count = vertex_bytes + normal_bytes + index_bytes

        return bytes_count / (1024 * 1024)

    def initializeGL(self):
        self.gl_initialized = True

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_NORMALIZE)

        glClearColor(0.08, 0.08, 0.08, 1.0)

        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)

        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.9, 0.9, 0.9, 1.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.25, 0.25, 0.25, 1.0])

        glShadeModel(GL_SMOOTH)

    def resizeGL(self, width, height):
        if height == 0:
            height = 1

        glViewport(0, 0, width, height)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()

        self.camera.apply_projection(width, height)

        glMatrixMode(GL_MODELVIEW)

    def paintGL(self):
        if self.mesh_dirty and self.mesh is not None:
            start = time.perf_counter()
            self.upload_mesh_to_gpu()
            self.last_upload_seconds = time.perf_counter() - start
            self.mesh_dirty = False

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        self.camera.apply_view()

        glLightfv(GL_LIGHT0, GL_POSITION, [3.0, 4.0, 5.0, 1.0])

        if self.render_index_count > 0:
            self.draw_mesh_indexed_vbo()
        else:
            self.draw_placeholder_cube()

    def clear_gpu_buffers(self):
        buffers = []

        if self.vertex_vbo:
            buffers.append(int(self.vertex_vbo))

        if self.normal_vbo:
            buffers.append(int(self.normal_vbo))

        if self.index_vbo:
            buffers.append(int(self.index_vbo))

        if buffers:
            glDeleteBuffers(len(buffers), buffers)

        self.vertex_vbo = 0
        self.normal_vbo = 0
        self.index_vbo = 0

        self.render_vertex_count = 0
        self.render_index_count = 0

    def upload_mesh_to_gpu(self):
        self.clear_gpu_buffers()

        if self.mesh is None:
            return

        vertices = np.ascontiguousarray(self.mesh.vertices.astype(np.float32))
        normals = np.ascontiguousarray(self.mesh.vertex_normals.astype(np.float32))
        indices = np.ascontiguousarray(self.mesh.faces.reshape(-1).astype(np.uint32))

        if len(vertices) == 0 or len(indices) == 0:
            return

        self.render_vertex_count = len(vertices)
        self.render_index_count = len(indices)

        self.vertex_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.vertex_vbo)
        glBufferData(
            GL_ARRAY_BUFFER,
            vertices.nbytes,
            vertices,
            GL_STATIC_DRAW,
        )

        self.normal_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.normal_vbo)
        glBufferData(
            GL_ARRAY_BUFFER,
            normals.nbytes,
            normals,
            GL_STATIC_DRAW,
        )

        self.index_vbo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.index_vbo)
        glBufferData(
            GL_ELEMENT_ARRAY_BUFFER,
            indices.nbytes,
            indices,
            GL_STATIC_DRAW,
        )

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

    def draw_mesh_indexed_vbo(self):
        glColor3f(0.78, 0.78, 0.78)

        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_NORMAL_ARRAY)

        glBindBuffer(GL_ARRAY_BUFFER, self.vertex_vbo)
        glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))

        glBindBuffer(GL_ARRAY_BUFFER, self.normal_vbo)
        glNormalPointer(GL_FLOAT, 0, ctypes.c_void_p(0))

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.index_vbo)

        glDrawElements(
            GL_TRIANGLES,
            self.render_index_count,
            GL_UNSIGNED_INT,
            ctypes.c_void_p(0),
        )

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

        glDisableClientState(GL_NORMAL_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)

    def draw_placeholder_cube(self):
        glDisable(GL_LIGHTING)

        glColor3f(0.4, 0.4, 0.4)

        glBegin(GL_LINES)

        points = [
            (-1, -1, -1), (1, -1, -1),
            (1, -1, -1), (1, 1, -1),
            (1, 1, -1), (-1, 1, -1),
            (-1, 1, -1), (-1, -1, -1),

            (-1, -1, 1), (1, -1, 1),
            (1, -1, 1), (1, 1, 1),
            (1, 1, 1), (-1, 1, 1),
            (-1, 1, 1), (-1, -1, 1),

            (-1, -1, -1), (-1, -1, 1),
            (1, -1, -1), (1, -1, 1),
            (1, 1, -1), (1, 1, 1),
            (-1, 1, -1), (-1, 1, 1),
        ]

        for point in points:
            glVertex3f(*point)

        glEnd()

        glEnable(GL_LIGHTING)

    def mousePressEvent(self, event):
        self.last_mouse_pos = event.position().toPoint()

    def mouseReleaseEvent(self, event):
        self.last_mouse_pos = None

    def mouseMoveEvent(self, event):
        if self.last_mouse_pos is None:
            self.last_mouse_pos = event.position().toPoint()
            return

        current_pos = event.position().toPoint()

        dx = current_pos.x() - self.last_mouse_pos.x()
        dy = current_pos.y() - self.last_mouse_pos.y()

        if event.buttons() & Qt.LeftButton:
            self.camera.orbit(dx, dy)

        elif event.buttons() & Qt.RightButton:
            self.camera.pan(dx, -dy)

        self.last_mouse_pos = current_pos
        self.update()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()

        self.camera.zoom(delta)

        self.update()