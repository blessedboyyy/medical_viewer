import sys
import time
from pathlib import Path
from datetime import datetime

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QSurfaceFormat
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QCheckBox,
)

from app.gl_widget import GLWidget
from loaders.stl_loader import load_stl
from loaders.dicom_loader import load_dicom_series
from reconstruction.marching_cubes import volume_to_mesh


def format_time(seconds: float | None) -> str:
    if seconds is None:
        return "not measured"
    return f"{seconds:.3f} s"


def format_mb(value: float) -> str:
    return f"{value:.2f} MB"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Medical Viewer")
        self.resize(1300, 800)

        self.current_dicom_folder: str | None = None

        self.gl_widget = GLWidget()
        self.setCentralWidget(self.gl_widget)

        self.create_menu()
        self.create_control_panel()

        self.statusBar().showMessage("Ready. Open STL file or DICOM folder.")

    def create_menu(self):
        file_menu = self.menuBar().addMenu("File")

        open_stl_action = QAction("Open STL", self)
        open_stl_action.triggered.connect(self.open_stl)
        file_menu.addAction(open_stl_action)

        open_dicom_action = QAction("Open DICOM Folder", self)
        open_dicom_action.triggered.connect(self.open_dicom_folder)
        file_menu.addAction(open_dicom_action)

        rebuild_dicom_action = QAction("Rebuild DICOM Mesh", self)
        rebuild_dicom_action.triggered.connect(self.rebuild_dicom_mesh)
        file_menu.addAction(rebuild_dicom_action)
        save_screenshot_action = QAction("Save Screenshot", self)
        save_screenshot_action.triggered.connect(self.save_screenshot)
        file_menu.addAction(save_screenshot_action)

    def create_control_panel(self):
        dock = QDockWidget("Controls", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)

        panel = QWidget()
        main_layout = QVBoxLayout(panel)

        # -------------------------
        # Input files
        # -------------------------
        input_group = QGroupBox("Input")
        input_layout = QVBoxLayout(input_group)

        self.open_stl_button = QPushButton("Open STL")
        self.open_stl_button.clicked.connect(self.open_stl)

        self.open_dicom_button = QPushButton("Open DICOM Folder")
        self.open_dicom_button.clicked.connect(self.open_dicom_folder)

        self.dicom_folder_label = QLabel("DICOM folder: not selected")
        self.dicom_folder_label.setWordWrap(True)

        input_layout.addWidget(self.open_stl_button)
        input_layout.addWidget(self.open_dicom_button)
        input_layout.addWidget(self.dicom_folder_label)

        main_layout.addWidget(input_group)

        # -------------------------
        # DICOM parameters
        # -------------------------
        dicom_group = QGroupBox("DICOM reconstruction")
        form_layout = QFormLayout(dicom_group)

        self.level_spin = QDoubleSpinBox()
        self.level_spin.setRange(-5000.0, 5000.0)
        self.level_spin.setDecimals(1)
        self.level_spin.setSingleStep(50.0)
        self.level_spin.setValue(300.0)
        form_layout.addRow("Isosurface level:", self.level_spin)

        self.downsample_spin = QSpinBox()
        self.downsample_spin.setRange(1, 8)
        self.downsample_spin.setSingleStep(1)
        self.downsample_spin.setValue(2)
        form_layout.addRow("Downsample:", self.downsample_spin)

        self.step_size_spin = QSpinBox()
        self.step_size_spin.setRange(1, 5)
        self.step_size_spin.setSingleStep(1)
        self.step_size_spin.setValue(1)
        form_layout.addRow("MC step size:", self.step_size_spin)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("mask — threshold + component filtering", "mask")
        self.mode_combo.addItem("raw — direct isosurface", "raw")
        form_layout.addRow("Mode:", self.mode_combo)

        self.smoothing_spin = QDoubleSpinBox()
        self.smoothing_spin.setRange(0.0, 5.0)
        self.smoothing_spin.setDecimals(2)
        self.smoothing_spin.setSingleStep(0.1)
        self.smoothing_spin.setValue(0.5)
        form_layout.addRow("Smoothing sigma:", self.smoothing_spin)

        self.min_component_spin = QSpinBox()
        self.min_component_spin.setRange(0, 1_000_000)
        self.min_component_spin.setSingleStep(100)
        self.min_component_spin.setValue(1000)
        form_layout.addRow("Min component voxels:", self.min_component_spin)

        self.keep_largest_checkbox = QCheckBox()
        self.keep_largest_checkbox.setChecked(False)
        form_layout.addRow("Keep largest only:", self.keep_largest_checkbox)

        self.backend_combo = QComboBox()
        self.backend_combo.addItem("skimage — optimized reference", "skimage")
        self.backend_combo.addItem("manual — own educational implementation", "manual")
        form_layout.addRow("MC backend:", self.backend_combo)

        main_layout.addWidget(dicom_group)

        # -------------------------
        # Actions
        # -------------------------
        action_group = QGroupBox("Actions")
        action_layout = QVBoxLayout(action_group)

        self.rebuild_dicom_button = QPushButton("Build / Rebuild DICOM Mesh")
        self.rebuild_dicom_button.clicked.connect(self.rebuild_dicom_mesh)

        self.save_screenshot_button = QPushButton("Save Screenshot")
        self.save_screenshot_button.clicked.connect(self.save_screenshot)

        action_layout.addWidget(self.rebuild_dicom_button)
        action_layout.addWidget(self.save_screenshot_button)

        main_layout.addWidget(action_group)

        # -------------------------
        # Log
        # -------------------------
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout(log_group)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(1000)

        log_layout.addWidget(self.log_box)

        main_layout.addWidget(log_group)

        main_layout.addStretch()

        dock.setWidget(panel)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def log(self, text: str):
        print(text)
        self.log_box.appendPlainText(text)

    def save_screenshot(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save screenshot",
            f"medical_viewer_{timestamp}.png",
            "PNG image (*.png);;JPEG image (*.jpg);;All files (*.*)",
        )

        if not path:
            return

        try:
            image = self.gl_widget.grabFramebuffer()

            if image.isNull():
                QMessageBox.warning(
                    self,
                    "Screenshot error",
                    "Could not grab OpenGL framebuffer.",
                )
                return

            saved = image.save(path)

            if not saved:
                QMessageBox.warning(
                    self,
                    "Screenshot error",
                    f"Could not save screenshot:\n{path}",
                )
                return

            self.log(
                "\n===== SCREENSHOT SAVED =====\n"
                f"file: {path}\n"
                "============================\n"
            )

            self.statusBar().showMessage(f"Screenshot saved: {path}")

        except Exception as error:
            QMessageBox.critical(
                self,
                "Screenshot error",
                str(error),
            )

    def open_stl(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open STL file",
            "",
            "STL files (*.stl);;All files (*.*)",
        )

        if not path:
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()

            total_start = time.perf_counter()

            load_start = time.perf_counter()
            loaded_mesh = load_stl(path)
            load_seconds = time.perf_counter() - load_start

            vbo_seconds = self.gl_widget.set_mesh(loaded_mesh)

            total_seconds = time.perf_counter() - total_start

            file_size_mb = Path(path).stat().st_size / (1024 * 1024)

            report = (
                "\n===== STL LOAD REPORT =====\n"
                f"file: {path}\n"
                f"file size: {file_size_mb:.2f} MB\n"
                f"vertices: {loaded_mesh.vertex_count}\n"
                f"triangles: {loaded_mesh.triangle_count}\n"
                f"render vertices: {self.gl_widget.render_vertex_count}\n"
                f"render indices: {self.gl_widget.render_index_count}\n"
                f"estimated VBO size: {format_mb(self.gl_widget.gpu_buffer_size_mb)}\n"
                f"STL load + normalization: {format_time(load_seconds)}\n"
                f"VBO upload: {format_time(vbo_seconds)}\n"
                f"total: {format_time(total_seconds)}\n"
                "===========================\n"
            )

            self.log(report)

            self.statusBar().showMessage(
                f"STL loaded | "
                f"file: {file_size_mb:.1f} MB | "
                f"triangles: {loaded_mesh.triangle_count} | "
                f"load: {load_seconds:.3f} s | "
                f"VBO: {vbo_seconds:.3f} s | "
                f"total: {total_seconds:.3f} s"
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "STL loading error",
                str(error),
            )

        finally:
            QApplication.restoreOverrideCursor()

    def open_dicom_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Open DICOM folder",
            "",
        )

        if not folder:
            return

        self.current_dicom_folder = folder
        self.dicom_folder_label.setText(f"DICOM folder: {folder}")

        self.rebuild_dicom_mesh()

    def rebuild_dicom_mesh(self):
        if not self.current_dicom_folder:
            QMessageBox.warning(
                self,
                "No DICOM folder",
                "Select a DICOM folder first.",
            )
            return

        folder = self.current_dicom_folder

        level = float(self.level_spin.value())
        downsample = int(self.downsample_spin.value())
        step_size = int(self.step_size_spin.value())
        reconstruction_mode = str(self.mode_combo.currentData())
        smoothing_sigma = float(self.smoothing_spin.value())
        min_component_voxels = int(self.min_component_spin.value())
        keep_largest_only = bool(self.keep_largest_checkbox.isChecked())
        mc_backend = str(self.backend_combo.currentData())

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)

            total_start = time.perf_counter()

            self.statusBar().showMessage("Loading DICOM series...")
            QApplication.processEvents()

            dicom_start = time.perf_counter()
            dicom_volume = load_dicom_series(
                folder=folder,
                downsample=downsample,
            )
            dicom_seconds = time.perf_counter() - dicom_start

            volume = dicom_volume.volume
            volume_min = float(np.min(volume))
            volume_max = float(np.max(volume))

            self.statusBar().showMessage(
                f"DICOM loaded. Shape: {volume.shape}. Running Marching Cubes..."
            )
            QApplication.processEvents()

            mc_start = time.perf_counter()
            mesh = volume_to_mesh(
                volume=volume,
                spacing=dicom_volume.spacing,
                level=level,
                step_size=step_size,
                smoothing_sigma=smoothing_sigma,
                mode=reconstruction_mode,
                min_component_voxels=min_component_voxels,
                keep_largest_only=keep_largest_only,
                backend=mc_backend,
            )
            mc_seconds = time.perf_counter() - mc_start

            vbo_seconds = self.gl_widget.set_mesh(mesh)

            total_seconds = time.perf_counter() - total_start

            report = (
                "\n===== DICOM LOAD REPORT =====\n"
                f"folder: {folder}\n"
                f"series UID: {dicom_volume.series_uid}\n"
                f"slices: {dicom_volume.slice_count}\n"
                f"volume shape: {volume.shape}\n"
                f"spacing (z, y, x): {dicom_volume.spacing}\n"
                f"intensity range: [{volume_min:.2f}, {volume_max:.2f}]\n"
                f"level: {level}\n"
                f"downsample: {downsample}\n"
                f"step size: {step_size}\n"
                f"mode: {reconstruction_mode}\n"
                f"Marching Cubes backend: {mc_backend}\n"
                f"smoothing sigma: {smoothing_sigma}\n"
                f"min component voxels: {min_component_voxels}\n"
                f"keep largest only: {keep_largest_only}\n"
                f"vertices: {mesh.vertex_count}\n"
                f"triangles: {mesh.triangle_count}\n"
                f"render vertices: {self.gl_widget.render_vertex_count}\n"
                f"render indices: {self.gl_widget.render_index_count}\n"
                f"estimated VBO size: {format_mb(self.gl_widget.gpu_buffer_size_mb)}\n"
                f"DICOM load: {format_time(dicom_seconds)}\n"
                f"Marching Cubes: {format_time(mc_seconds)}\n"
                f"VBO upload: {format_time(vbo_seconds)}\n"
                f"total: {format_time(total_seconds)}\n"
                "=============================\n"
            )

            self.log(report)

            self.statusBar().showMessage(
                f"DICOM loaded | "
                f"volume: {volume.shape} | "
                f"triangles: {mesh.triangle_count} | "
                f"DICOM: {dicom_seconds:.3f} s | "
                f"MC ({mc_backend}): {mc_seconds:.3f} s | "
                f"VBO: {vbo_seconds:.3f} s | "
                f"total: {total_seconds:.3f} s"
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "DICOM loading error",
                str(error),
            )

        finally:
            QApplication.restoreOverrideCursor()


if __name__ == "__main__":
    fmt = QSurfaceFormat()
    fmt.setDepthBufferSize(24)
    fmt.setVersion(2, 1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())