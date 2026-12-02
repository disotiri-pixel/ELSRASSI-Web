import io
import json
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from elsrassi_core import (
    SolverConfig,
    acceleration_to_cm_s2,
    run_analysis,
    validate_custom_curves,
    validate_profile,
)

APP_TITLE = "ELSRASSI Desktop"
PROJECT_FILTER = "ELSRASSI Project (*.elsr);;JSON (*.json)"
PROFILE_COLUMNS = [
    "thickness_m",
    "Vs_mps",
    "density_Mg_m3",
    "damping_percent",
    "PI",
    "OCR",
    "K0",
    "curve_id",
]


def default_profile():
    return pd.DataFrame(
        {
            "thickness_m": np.ones(30),
            "Vs_mps": np.r_[np.full(10, 160.0), np.full(10, 350.0), np.full(10, 460.0)],
            "density_Mg_m3": np.full(30, 1.8),
            "damping_percent": np.full(30, 2.0),
            "PI": np.zeros(30),
            "OCR": np.ones(30),
            "K0": np.full(30, 0.5),
            "curve_id": ["A"] * 30,
        }
    )


class PlotCanvas(FigureCanvas):
    def __init__(self):
        self.figure = Figure(figsize=(7, 5), tight_layout=True)
        super().__init__(self.figure)

    def clear_plot(self):
        self.figure.clear()
        self.draw_idle()


class ELSRASSIMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1500, 900)

        self.motion_path = None
        self.custom_curves_path = None
        self.custom_curves = None
        self.project_path = None

        self.result = None
        self.last_config = None
        self.last_profile = None
        self.last_curves = None
        self.last_settings = None

        self._build_actions()
        self._build_ui()
        self._load_profile_df(default_profile())
        self._update_analysis_controls()
        self._update_groundwater_controls()
        self._set_status("Ready")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_actions(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        new_action = QAction("&New project", self)
        open_action = QAction("&Open project…", self)
        save_action = QAction("&Save project", self)
        save_as_action = QAction("Save project &as…", self)
        export_action = QAction("&Export results ZIP…", self)
        exit_action = QAction("E&xit", self)

        new_action.setShortcut("Ctrl+N")
        open_action.setShortcut("Ctrl+O")
        save_action.setShortcut("Ctrl+S")
        export_action.setShortcut("Ctrl+E")

        new_action.triggered.connect(self.new_project)
        open_action.triggered.connect(self.open_project)
        save_action.triggered.connect(self.save_project)
        save_as_action.triggered.connect(lambda: self.save_project(save_as=True))
        export_action.triggered.connect(self.export_results)
        exit_action.triggered.connect(self.close)

        for action in (new_action, open_action, save_action, save_as_action):
            file_menu.addAction(action)
        file_menu.addSeparator()
        file_menu.addAction(export_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

        help_menu = menubar.addMenu("&Help")
        about_action = QAction("&About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.input_tabs = QTabWidget()
        self.input_tabs.addTab(self._build_motion_tab(), "Input motion")
        self.input_tabs.addTab(self._build_profile_tab(), "Soil profile")
        self.input_tabs.addTab(self._build_settings_tab(), "Analysis")
        left_layout.addWidget(self.input_tabs, 1)

        run_row = QHBoxLayout()
        self.run_button = QPushButton("Run analysis")
        self.run_button.setMinimumHeight(42)
        self.run_button.clicked.connect(self.run_current_analysis)
        self.save_project_button = QPushButton("Save project")
        self.save_project_button.clicked.connect(self.save_project)
        run_row.addWidget(self.run_button, 2)
        run_row.addWidget(self.save_project_button, 1)
        left_layout.addLayout(run_row)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.results_tabs = QTabWidget()
        self.results_tabs.addTab(self._build_summary_tab(), "Summary")
        self.results_tabs.addTab(self._build_time_tab(), "Time history")
        self.results_tabs.addTab(self._build_spectra_tab(), "Transfer / FAS")
        self.results_tabs.addTab(self._build_profiles_tab(), "Profiles")
        self.results_tabs.addTab(self._build_convergence_tab(), "Convergence")
        self.results_tabs.addTab(self._build_results_table_tab(), "Layer results")
        right_layout.addWidget(self.results_tabs, 1)

        export_row = QHBoxLayout()
        export_row.addStretch(1)
        self.export_button = QPushButton("Export complete results ZIP…")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        export_row.addWidget(self.export_button)
        right_layout.addLayout(export_row)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 7)

        self.status_label = QLabel()
        root.addWidget(self.status_label)

    def _build_motion_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        group = QGroupBox("Acceleration record")
        grid = QGridLayout(group)

        self.motion_edit = QLineEdit()
        self.motion_edit.setReadOnly(True)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_motion)

        self.units_combo = QComboBox()
        self.units_combo.addItems(["cm/s²", "m/s²", "g"])

        self.scale_spin = self._dspin(1.0, -1e9, 1e9, 6)
        self.dt_spin = self._dspin(0.005, 1e-8, 1000.0, 8)

        self.location_combo = QComboBox()
        self.location_combo.addItems(["Outcrop bedrock", "Within bedrock"])

        grid.addWidget(QLabel("Record"), 0, 0)
        grid.addWidget(self.motion_edit, 0, 1)
        grid.addWidget(browse, 0, 2)
        grid.addWidget(QLabel("Units"), 1, 0)
        grid.addWidget(self.units_combo, 1, 1)
        grid.addWidget(QLabel("Scale factor"), 2, 0)
        grid.addWidget(self.scale_spin, 2, 1)
        grid.addWidget(QLabel("dt for 1-column files (s)"), 3, 0)
        grid.addWidget(self.dt_spin, 3, 1)
        grid.addWidget(QLabel("Input location"), 4, 0)
        grid.addWidget(self.location_combo, 4, 1)

        self.motion_info = QLabel("No motion loaded.")
        self.motion_info.setWordWrap(True)

        layout.addWidget(group)
        layout.addWidget(self.motion_info)
        layout.addStretch(1)
        return w

    def _build_profile_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        controls = QHBoxLayout()
        load_btn = QPushButton("Load CSV…")
        save_btn = QPushButton("Save CSV…")
        add_btn = QPushButton("Add layer")
        remove_btn = QPushButton("Remove selected")
        reset_btn = QPushButton("Default profile")
        load_btn.clicked.connect(self.load_profile_csv)
        save_btn.clicked.connect(self.save_profile_csv)
        add_btn.clicked.connect(self.add_profile_row)
        remove_btn.clicked.connect(self.remove_profile_rows)
        reset_btn.clicked.connect(lambda: self._load_profile_df(default_profile()))

        for button in (load_btn, save_btn, add_btn, remove_btn, reset_btn):
            controls.addWidget(button)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.profile_table = QTableWidget()
        self.profile_table.setColumnCount(len(PROFILE_COLUMNS))
        self.profile_table.setHorizontalHeaderLabels(PROFILE_COLUMNS)
        self.profile_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.profile_table, 1)

        rock = QGroupBox("Bedrock")
        rock_form = QFormLayout(rock)
        self.rock_vs = self._dspin(1000.0, 1.0, 10000.0, 2)
        self.rock_rho = self._dspin(2.5, 0.1, 10.0, 3)
        self.rock_damping = self._dspin(2.0, 0.0, 100.0, 3)
        rock_form.addRow("Vs (m/s)", self.rock_vs)
        rock_form.addRow("Density (Mg/m³)", self.rock_rho)
        rock_form.addRow("Damping (%)", self.rock_damping)
        layout.addWidget(rock)

        return w

    def _build_settings_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        general = QGroupBox("Analysis")
        form = QFormLayout(general)

        self.analysis_combo = QComboBox()
        self.analysis_combo.addItems(["Linear", "Equivalent linear"])
        self.analysis_combo.setCurrentText("Equivalent linear")

        self.gw_check = QCheckBox("Include groundwater")
        self.gw_depth = self._dspin(5.0, -1000.0, 10000.0, 3)

        form.addRow("Analysis type", self.analysis_combo)
        form.addRow(self.gw_check)
        form.addRow("Groundwater depth (m)", self.gw_depth)
        layout.addWidget(general)

        self.equiv_group = QGroupBox("Equivalent-linear iteration")
        ef = QFormLayout(self.equiv_group)

        self.r_spin = self._dspin(0.65, 0.01, 1.0, 4)
        self.iter_spin = QSpinBox()
        self.iter_spin.setRange(1, 1000)
        self.iter_spin.setValue(20)
        self.tol_spin = self._dspin(3.0, 0.001, 100.0, 4)
        self.relax_spin = self._dspin(0.5, 0.01, 1.0, 4)

        ef.addRow("Effective strain ratio R", self.r_spin)
        ef.addRow("Max iterations", self.iter_spin)
        ef.addRow("Convergence tolerance (%)", self.tol_spin)
        ef.addRow("Under-relaxation", self.relax_spin)
        layout.addWidget(self.equiv_group)

        self.curve_group = QGroupBox("Soil curves")
        cf = QFormLayout(self.curve_group)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["Darendeli", "Custom"])

        self.pi_spin = self._dspin(0.0, 0.0, 500.0, 3)
        self.ocr_spin = self._dspin(1.0, 0.001, 1000.0, 4)
        self.k0_spin = self._dspin(0.5, 0.0, 10.0, 4)
        self.alpha_spin = self._dspin(0.919, 0.001, 10.0, 5)
        self.cycles_spin = self._dspin(10.0, 0.001, 1e6, 3)
        self.freq_spin = self._dspin(1.0, 0.001, 1e6, 4)
        self.layer_specific_check = QCheckBox("Use PI / OCR / K0 from each profile row")

        cf.addRow("Constitutive model", self.model_combo)
        cf.addRow("PI", self.pi_spin)
        cf.addRow("OCR", self.ocr_spin)
        cf.addRow("K₀", self.k0_spin)
        cf.addRow("Darendeli α", self.alpha_spin)
        cf.addRow("Equivalent cycles", self.cycles_spin)
        cf.addRow("Loading frequency (Hz)", self.freq_spin)
        cf.addRow(self.layer_specific_check)

        custom_row = QWidget()
        custom_layout = QHBoxLayout(custom_row)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        self.curves_edit = QLineEdit()
        self.curves_edit.setReadOnly(True)
        self.curves_button = QPushButton("Load custom curves…")
        self.curves_button.clicked.connect(self.load_custom_curves)
        custom_layout.addWidget(self.curves_edit, 1)
        custom_layout.addWidget(self.curves_button)
        cf.addRow("Custom curves CSV", custom_row)

        layout.addWidget(self.curve_group)
        layout.addStretch(1)

        self.analysis_combo.currentTextChanged.connect(self._update_analysis_controls)
        self.model_combo.currentTextChanged.connect(self._update_analysis_controls)
        self.gw_check.toggled.connect(self._update_groundwater_controls)
        return w

    def _build_summary_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setPlainText("Run an analysis to view results.")
        layout.addWidget(self.summary_text)
        return w

    def _build_time_tab(self):
        self.time_canvas = PlotCanvas()
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(self.time_canvas)
        return w

    def _build_spectra_tab(self):
        self.spectra_canvas = PlotCanvas()
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(self.spectra_canvas)
        return w

    def _build_profiles_tab(self):
        self.profiles_canvas = PlotCanvas()
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(self.profiles_canvas)
        return w

    def _build_convergence_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.convergence_table = QTableWidget()
        self.convergence_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.convergence_table)
        return w

    def _build_results_table_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.results_table = QTableWidget()
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.results_table)
        return w

    @staticmethod
    def _dspin(value, minimum, maximum, decimals):
        x = QDoubleSpinBox()
        x.setRange(minimum, maximum)
        x.setDecimals(decimals)
        x.setValue(value)
        x.setKeyboardTracking(False)
        return x

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------
    def browse_motion(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open acceleration record",
            "",
            "Data files (*.txt *.csv *.dat);;All files (*)",
        )
        if not path:
            return

        self.motion_path = path
        self.motion_edit.setText(path)
        try:
            _, dt, count = self._read_motion(path, preview=True)
            self.motion_info.setText(
                f"{count:,} samples · inferred/selected dt = {dt:.8g} s"
            )
        except Exception as exc:
            self.motion_info.setText(str(exc))

    def _read_motion(self, path, preview=False):
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        data = (
            pd.read_csv(
                io.StringIO(text),
                sep=r"[\s,;]+",
                engine="python",
                header=None,
                comment="#",
            )
            .apply(pd.to_numeric, errors="coerce")
            .dropna(how="all")
            .dropna(axis=1, how="all")
        )

        if data.shape[1] not in (1, 2):
            raise ValueError(
                "Motion must have one acceleration column or two columns: time, acceleration."
            )

        dt = float(self.dt_spin.value())
        raw = data.iloc[:, -1].to_numpy(float)

        if data.shape[1] == 2:
            t = data.iloc[:, 0].to_numpy(float)
            if len(t) < 2:
                raise ValueError("Two-column motion must contain at least two samples.")
            dt_med = float(np.median(np.diff(t)))
            if np.max(np.abs(np.diff(t) - dt_med)) <= max(
                1e-10, 1e-4 * abs(dt_med)
            ):
                dt = dt_med
            elif not preview:
                QMessageBox.warning(
                    self,
                    "Nonuniform time column",
                    "The time column is nonuniform. The manual dt value will be used.",
                )

        acc = acceleration_to_cm_s2(
            raw * float(self.scale_spin.value()),
            self.units_combo.currentText(),
        )
        return acc, dt, len(acc)

    def _load_profile_df(self, df):
        p = validate_profile(df)
        self.profile_table.setRowCount(len(p))
        for row in range(len(p)):
            for col, name in enumerate(PROFILE_COLUMNS):
                self.profile_table.setItem(
                    row, col, QTableWidgetItem(str(p.iloc[row][name]))
                )

    def _profile_df(self):
        rows = []
        for row in range(self.profile_table.rowCount()):
            record = {}
            for col, name in enumerate(PROFILE_COLUMNS):
                item = self.profile_table.item(row, col)
                record[name] = "" if item is None else item.text().strip()
            rows.append(record)

        if not rows:
            raise ValueError("The soil profile contains no layers.")

        return validate_profile(pd.DataFrame(rows))

    def load_profile_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load soil profile", "", "CSV files (*.csv)"
        )
        if not path:
            return
        try:
            self._load_profile_df(pd.read_csv(path))
        except Exception as exc:
            self._show_error("Could not load profile", exc)

    def save_profile_csv(self):
        try:
            profile = self._profile_df()
        except Exception as exc:
            self._show_error("Invalid profile", exc)
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Save soil profile", "profile.csv", "CSV files (*.csv)"
        )
        if path:
            if not path.lower().endswith(".csv"):
                path += ".csv"
            profile.to_csv(path, index=False)

    def add_profile_row(self):
        row = self.profile_table.rowCount()
        self.profile_table.insertRow(row)
        defaults = [1.0, 200.0, 1.8, 2.0, 0.0, 1.0, 0.5, "A"]
        for col, value in enumerate(defaults):
            self.profile_table.setItem(row, col, QTableWidgetItem(str(value)))

    def remove_profile_rows(self):
        rows = sorted(
            {index.row() for index in self.profile_table.selectedIndexes()},
            reverse=True,
        )
        for row in rows:
            self.profile_table.removeRow(row)

    def load_custom_curves(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load custom curves", "", "CSV files (*.csv)"
        )
        if not path:
            return
        try:
            curves = validate_custom_curves(pd.read_csv(path))
            self.custom_curves_path = path
            self.custom_curves = curves
            self.curves_edit.setText(path)
        except Exception as exc:
            self._show_error("Could not load custom curves", exc)

    def _update_groundwater_controls(self):
        self.gw_depth.setEnabled(self.gw_check.isChecked())

    def _update_analysis_controls(self):
        equivalent = self.analysis_combo.currentText() == "Equivalent linear"
        self.equiv_group.setEnabled(equivalent)
        self.curve_group.setEnabled(equivalent)

        custom = equivalent and self.model_combo.currentText() == "Custom"
        for widget in (
            self.pi_spin,
            self.ocr_spin,
            self.k0_spin,
            self.alpha_spin,
            self.cycles_spin,
            self.freq_spin,
            self.layer_specific_check,
        ):
            widget.setEnabled(equivalent and not custom)

        self.curves_edit.setEnabled(custom)
        self.curves_button.setEnabled(custom)

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def _make_config(self):
        return SolverConfig(
            analysis_type=self.analysis_combo.currentText(),
            input_location=self.location_combo.currentText(),
            effective_strain_ratio=float(self.r_spin.value()),
            max_iterations=int(self.iter_spin.value()),
            convergence_tolerance=float(self.tol_spin.value()) / 100.0,
            relaxation=float(self.relax_spin.value()),
            constitutive_model=self.model_combo.currentText(),
            groundwater_depth_m=(
                float(self.gw_depth.value()) if self.gw_check.isChecked() else np.inf
            ),
            rock_vs_mps=float(self.rock_vs.value()),
            rock_density_mg_m3=float(self.rock_rho.value()),
            rock_damping_percent=float(self.rock_damping.value()),
            darendeli_pi=float(self.pi_spin.value()),
            darendeli_alpha=float(self.alpha_spin.value()),
            darendeli_ocr=float(self.ocr_spin.value()),
            darendeli_n_cycles=float(self.cycles_spin.value()),
            darendeli_frequency_hz=float(self.freq_spin.value()),
            darendeli_k0=float(self.k0_spin.value()),
            use_layer_specific_darendeli=bool(
                self.layer_specific_check.isChecked()
            ),
        )

    def run_current_analysis(self):
        if not self.motion_path:
            QMessageBox.warning(
                self, "Input motion", "Select an acceleration record first."
            )
            self.input_tabs.setCurrentIndex(0)
            return

        try:
            acc, dt, sample_count = self._read_motion(self.motion_path)
            profile = self._profile_df()
            cfg = self._make_config()

            curves = None
            if (
                cfg.analysis_type == "Equivalent linear"
                and cfg.constitutive_model == "Custom"
            ):
                if self.custom_curves is None:
                    raise ValueError(
                        "Load a custom curves CSV before running a custom-curve analysis."
                    )
                curves = validate_custom_curves(self.custom_curves)

            self._set_status("Running analysis…")
            QApplication.processEvents()

            result = run_analysis(acc, dt, profile, cfg, curves)

            self.result = result
            self.last_config = cfg
            self.last_profile = profile.copy()
            self.last_curves = None if curves is None else curves.copy()
            self.last_settings = {
                **self._json_safe(asdict(cfg)),
                "record_path": str(self.motion_path),
                "record_name": Path(self.motion_path).name,
                "record_units": self.units_combo.currentText(),
                "scale_factor": float(self.scale_spin.value()),
                "dt_s": float(dt),
                "n_samples": int(sample_count),
            }

            self._show_results()
            self.export_button.setEnabled(True)
            self._set_status("Analysis complete.")
            self.results_tabs.setCurrentIndex(0)

        except Exception as exc:
            self._set_status("Analysis failed.")
            self._show_error("Analysis error", exc)

    def _show_results(self):
        r = self.result
        s = r["summary"]

        lines = [
            f"Surface PGA: {s['surface_PGA_cm_s2']:.6g} cm/s²",
            f"Input PGA: {s['input_PGA_cm_s2']:.6g} cm/s²",
            f"Analysis: {self.last_config.analysis_type}",
            f"Input location: {self.last_config.input_location}",
        ]

        if self.last_config.analysis_type == "Equivalent linear":
            lines += [
                f"Converged: {'Yes' if s['converged'] else 'No'}",
                f"Iterations: {s['iterations']}",
                f"Soil curves: {self.last_config.constitutive_model}",
            ]

        self.summary_text.setPlainText("\n".join(lines))

        # Time histories
        fig = self.time_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(r["time"], r["input"], label="Input", linewidth=1)
        ax.plot(r["time"], r["surface"], label="Surface", linewidth=1)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Acceleration (cm/s²)")
        ax.grid(True, alpha=0.25)
        ax.legend()
        self.time_canvas.draw_idle()

        # Transfer function and Fourier spectra
        fig = self.spectra_canvas.figure
        fig.clear()
        ax1 = fig.add_subplot(121)
        ax1.plot(r["freq"], r["tf"])
        ax1.set_xlabel("Frequency (Hz)")
        ax1.set_ylabel("Transfer amplitude")
        ax1.grid(True, alpha=0.25)

        ax2 = fig.add_subplot(122)
        positive = r["freq"] > 0
        ax2.loglog(r["freq"][positive], r["fas_in"][positive], label="Input")
        ax2.loglog(r["freq"][positive], r["fas_out"][positive], label="Surface")
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Fourier amplitude")
        ax2.grid(True, which="both", alpha=0.25)
        ax2.legend()
        self.spectra_canvas.draw_idle()

        # Depth profiles
        layers = r["layers"]
        interfaces = r["interfaces"]

        fig = self.profiles_canvas.figure
        fig.clear()
        axes = [fig.add_subplot(2, 3, i + 1) for i in range(6)]

        self._plot_step_profile(
            axes[0],
            layers["Vs_final_mps"].to_numpy(),
            interfaces,
            "Vs (m/s)",
        )

        axes[1].plot(r["max_acc"], r["acc_depth"])
        axes[1].set_xlabel("Max acceleration (cm/s²)")

        axes[2].plot(
            layers["max_shear_stress_kPa"], layers["mid_depth_m"]
        )
        axes[2].set_xlabel("Max shear stress (kPa)")

        axes[3].plot(
            layers["max_strain_percent"], layers["mid_depth_m"]
        )
        axes[3].set_xlabel("Max shear strain (%)")

        axes[4].plot(
            layers["damping_percent"], layers["mid_depth_m"]
        )
        axes[4].set_xlabel("Damping ratio (%)")

        axes[5].plot(
            layers["G_over_Gmax"], layers["mid_depth_m"]
        )
        axes[5].set_xlabel("G/Gmax")

        for ax in axes:
            ax.set_ylabel("Depth (m)")
            ax.invert_yaxis()
            ax.grid(True, alpha=0.25)

        self.profiles_canvas.draw_idle()

        self._fill_table(self.convergence_table, r["history"])
        self._fill_table(self.results_table, layers)

    @staticmethod
    def _plot_step_profile(ax, values, interfaces, xlabel):
        x = np.repeat(values, 2)
        y = np.column_stack([interfaces[:-1], interfaces[1:]]).reshape(-1)
        ax.plot(x, y)
        ax.set_xlabel(xlabel)

    @staticmethod
    def _fill_table(table, df):
        table.clear()
        table.setRowCount(len(df))
        table.setColumnCount(len(df.columns))
        table.setHorizontalHeaderLabels([str(c) for c in df.columns])

        for row in range(len(df)):
            for col, name in enumerate(df.columns):
                value = df.iloc[row, col]
                if isinstance(value, (float, np.floating)):
                    text = f"{value:.8g}"
                else:
                    text = str(value)
                table.setItem(row, col, QTableWidgetItem(text))

        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

    # ------------------------------------------------------------------
    # Project save / load
    # ------------------------------------------------------------------
    def _project_dict(self):
        profile = self._profile_df()
        cfg = self._make_config()

        curves_records = None
        if self.custom_curves is not None:
            curves_records = self.custom_curves.to_dict(orient="records")

        return {
            "format": "ELSRASSI Desktop Project",
            "version": 1,
            "motion": {
                "path": self.motion_path,
                "units": self.units_combo.currentText(),
                "scale_factor": float(self.scale_spin.value()),
                "dt_s": float(self.dt_spin.value()),
                "input_location": self.location_combo.currentText(),
            },
            "profile": profile.to_dict(orient="records"),
            "bedrock": {
                "Vs_mps": float(self.rock_vs.value()),
                "density_Mg_m3": float(self.rock_rho.value()),
                "damping_percent": float(self.rock_damping.value()),
            },
            "analysis": self._json_safe(asdict(cfg)),
            "custom_curves_path": self.custom_curves_path,
            "custom_curves": curves_records,
        }

    def new_project(self):
        self.motion_path = None
        self.custom_curves_path = None
        self.custom_curves = None
        self.project_path = None
        self.result = None
        self.last_config = None
        self.last_profile = None
        self.last_curves = None
        self.last_settings = None

        self.motion_edit.clear()
        self.curves_edit.clear()
        self.motion_info.setText("No motion loaded.")

        self.units_combo.setCurrentText("cm/s²")
        self.scale_spin.setValue(1.0)
        self.dt_spin.setValue(0.005)
        self.location_combo.setCurrentText("Outcrop bedrock")

        self._load_profile_df(default_profile())
        self.rock_vs.setValue(1000.0)
        self.rock_rho.setValue(2.5)
        self.rock_damping.setValue(2.0)

        self.analysis_combo.setCurrentText("Equivalent linear")
        self.gw_check.setChecked(False)
        self.gw_depth.setValue(5.0)
        self.r_spin.setValue(0.65)
        self.iter_spin.setValue(20)
        self.tol_spin.setValue(3.0)
        self.relax_spin.setValue(0.5)
        self.model_combo.setCurrentText("Darendeli")
        self.pi_spin.setValue(0.0)
        self.ocr_spin.setValue(1.0)
        self.k0_spin.setValue(0.5)
        self.alpha_spin.setValue(0.919)
        self.cycles_spin.setValue(10.0)
        self.freq_spin.setValue(1.0)
        self.layer_specific_check.setChecked(False)

        self.export_button.setEnabled(False)
        self.summary_text.setPlainText("Run an analysis to view results.")

        for canvas in (
            self.time_canvas,
            self.spectra_canvas,
            self.profiles_canvas,
        ):
            canvas.clear_plot()

        self.convergence_table.clear()
        self.convergence_table.setRowCount(0)
        self.results_table.clear()
        self.results_table.setRowCount(0)

        self._update_analysis_controls()
        self._update_groundwater_controls()
        self._set_status("New project.")

    def save_project(self, checked=False, save_as=False):
        try:
            data = self._project_dict()
        except Exception as exc:
            self._show_error("Cannot save project", exc)
            return

        path = self.project_path
        if save_as or not path:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save project",
                "analysis.elsr",
                PROJECT_FILTER,
            )
            if not path:
                return
            if not Path(path).suffix:
                path += ".elsr"

        Path(path).write_text(
            json.dumps(data, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        self.project_path = path
        self._set_status(f"Project saved: {path}")

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", "", PROJECT_FILTER
        )
        if not path:
            return

        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))

            motion = data.get("motion", {})
            self.motion_path = motion.get("path")
            self.motion_edit.setText(self.motion_path or "")
            self.units_combo.setCurrentText(
                motion.get("units", "cm/s²")
            )
            self.scale_spin.setValue(
                float(motion.get("scale_factor", 1.0))
            )
            self.dt_spin.setValue(
                float(motion.get("dt_s", 0.005))
            )
            self.location_combo.setCurrentText(
                motion.get("input_location", "Outcrop bedrock")
            )

            self._load_profile_df(pd.DataFrame(data["profile"]))

            rock = data.get("bedrock", {})
            self.rock_vs.setValue(float(rock.get("Vs_mps", 1000.0)))
            self.rock_rho.setValue(
                float(rock.get("density_Mg_m3", 2.5))
            )
            self.rock_damping.setValue(
                float(rock.get("damping_percent", 2.0))
            )

            analysis = data.get("analysis", {})
            self.analysis_combo.setCurrentText(
                analysis.get("analysis_type", "Equivalent linear")
            )

            gw = analysis.get("groundwater_depth_m")
            self.gw_check.setChecked(gw is not None)
            if gw is not None:
                self.gw_depth.setValue(float(gw))

            self.r_spin.setValue(
                float(analysis.get("effective_strain_ratio", 0.65))
            )
            self.iter_spin.setValue(
                int(analysis.get("max_iterations", 20))
            )
            self.tol_spin.setValue(
                float(analysis.get("convergence_tolerance", 0.03))
                * 100.0
            )
            self.relax_spin.setValue(
                float(analysis.get("relaxation", 0.5))
            )
            self.model_combo.setCurrentText(
                analysis.get("constitutive_model", "Darendeli")
            )
            self.pi_spin.setValue(
                float(analysis.get("darendeli_pi", 0.0))
            )
            self.ocr_spin.setValue(
                float(analysis.get("darendeli_ocr", 1.0))
            )
            self.k0_spin.setValue(
                float(analysis.get("darendeli_k0", 0.5))
            )
            self.alpha_spin.setValue(
                float(analysis.get("darendeli_alpha", 0.919))
            )
            self.cycles_spin.setValue(
                float(analysis.get("darendeli_n_cycles", 10.0))
            )
            self.freq_spin.setValue(
                float(analysis.get("darendeli_frequency_hz", 1.0))
            )
            self.layer_specific_check.setChecked(
                bool(
                    analysis.get(
                        "use_layer_specific_darendeli", False
                    )
                )
            )

            self.custom_curves_path = data.get("custom_curves_path")
            curve_records = data.get("custom_curves")
            self.custom_curves = None

            if curve_records:
                self.custom_curves = validate_custom_curves(
                    pd.DataFrame(curve_records)
                )
                self.curves_edit.setText(
                    self.custom_curves_path
                    or "Embedded custom curves"
                )
            elif (
                self.custom_curves_path
                and Path(self.custom_curves_path).exists()
            ):
                self.custom_curves = validate_custom_curves(
                    pd.read_csv(self.custom_curves_path)
                )
                self.curves_edit.setText(self.custom_curves_path)
            else:
                self.curves_edit.setText(
                    self.custom_curves_path or ""
                )

            self.project_path = path
            self.result = None
            self.export_button.setEnabled(False)

            if self.motion_path and Path(self.motion_path).exists():
                _, dt, count = self._read_motion(
                    self.motion_path, preview=True
                )
                self.motion_info.setText(
                    f"{count:,} samples · inferred/selected dt = {dt:.8g} s"
                )
            elif self.motion_path:
                self.motion_info.setText(
                    "Saved motion path is not available on this computer."
                )
            else:
                self.motion_info.setText("No motion loaded.")

            self._update_analysis_controls()
            self._update_groundwater_controls()
            self._set_status(f"Project loaded: {path}")

        except Exception as exc:
            self._show_error("Could not open project", exc)

    # ------------------------------------------------------------------
    # Result export
    # ------------------------------------------------------------------
    def export_results(self):
        if self.result is None:
            QMessageBox.information(
                self, "Export results", "Run an analysis first."
            )
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export complete results",
            "elsrassi_results.zip",
            "ZIP archive (*.zip)",
        )
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"

        try:
            self._write_results_zip(path)
            self._set_status(f"Results exported: {path}")
        except Exception as exc:
            self._show_error("Export failed", exc)

    def _write_results_zip(self, path):
        r = self.result
        summary = r["summary"]

        time_csv = pd.DataFrame(
            {
                "time_s": r["time"],
                "input_acc_cm_s2": r["input"],
                "surface_acc_cm_s2": r["surface"],
            }
        ).to_csv(index=False)

        transfer_csv = pd.DataFrame(
            {
                "frequency_Hz": r["freq"],
                "transfer_function_amplitude": r["tf"],
            }
        ).to_csv(index=False)

        fas_csv = pd.DataFrame(
            {
                "frequency_Hz": r["freq"],
                "input_fourier_amplitude": r["fas_in"],
                "surface_fourier_amplitude": r["fas_out"],
            }
        ).to_csv(index=False)

        acceleration_profile_csv = pd.DataFrame(
            {
                "depth_m": r["acc_depth"],
                "maximum_acceleration_cm_s2": r["max_acc"],
            }
        ).to_csv(index=False)

        readme = """ELSRASSI Desktop analysis package

profile_results.csv: layer-midpoint compatible properties and response maxima
time_history.csv: processed input and surface acceleration histories
transfer_function.csv: input-to-surface transfer-function amplitude
fourier_spectra.csv: input and surface Fourier amplitude spectra
maximum_acceleration_profile.csv: maximum acceleration by response depth
convergence_history.csv: equivalent-linear iteration errors
analysis_settings.json: settings captured when the run was executed
input_profile.csv: soil profile used in the run
custom_curves.csv: custom curves when applicable
summary.json: principal run summary
"""

        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("README.txt", readme)
            z.writestr(
                "profile_results.csv",
                r["layers"].to_csv(index=False),
            )
            z.writestr("time_history.csv", time_csv)
            z.writestr("transfer_function.csv", transfer_csv)
            z.writestr("fourier_spectra.csv", fas_csv)
            z.writestr(
                "maximum_acceleration_profile.csv",
                acceleration_profile_csv,
            )
            z.writestr(
                "convergence_history.csv",
                r["history"].to_csv(index=False),
            )
            z.writestr(
                "analysis_settings.json",
                json.dumps(
                    self.last_settings,
                    indent=2,
                    allow_nan=False,
                ),
            )
            z.writestr(
                "input_profile.csv",
                self.last_profile.to_csv(index=False),
            )
            if (
                self.last_config.constitutive_model == "Custom"
                and self.last_curves is not None
            ):
                z.writestr(
                    "custom_curves.csv",
                    self.last_curves.to_csv(index=False),
                )
            z.writestr(
                "summary.json",
                json.dumps(summary, indent=2, allow_nan=False),
            )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _json_safe(obj):
        out = {}
        for key, value in obj.items():
            if isinstance(value, (np.floating, float)) and np.isinf(value):
                out[key] = None
            elif isinstance(value, np.integer):
                out[key] = int(value)
            elif isinstance(value, np.floating):
                out[key] = float(value)
            else:
                out[key] = value
        return out

    def _set_status(self, text):
        self.status_label.setText(text)
        self.statusBar().showMessage(text)

    def _show_error(self, title, exc):
        QMessageBox.critical(self, title, str(exc))

    def show_about(self):
        QMessageBox.about(
            self,
            "About ELSRASSI Desktop",
            "ELSRASSI Desktop\n\n"
            "1D linear and equivalent-linear site-response analysis "
            "for vertically propagating SH waves.\n\n"
            "The desktop interface uses the same validated Python numerical "
            "core as ELSRASSI Web.",
        )


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("ELSRASSI")
    window = ELSRASSIMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
