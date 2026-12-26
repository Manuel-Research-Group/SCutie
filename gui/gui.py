import functools
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from PySide6.QtWidgets import (QWidget, QComboBox, QCheckBox, QHBoxLayout, QLabel, QPushButton,
                               QTextEdit, QSpinBox, QPlainTextEdit, QVBoxLayout, QSizePolicy,
                               QButtonGroup, QSlider, QRadioButton, QApplication, QFileDialog,
                               QLineEdit, QMenuBar, QMenu, QToolTip, QRubberBand, QGridLayout,
                               QStackedWidget, QDialog, QDialogButtonBox, QFormLayout,
                               QToolButton, QMessageBox, QWidgetAction)
from PySide6.QtGui import (QKeySequence, QShortcut, QTextCursor, QImage, QPixmap, QIcon, QAction, QActionGroup,
                            QRegularExpressionValidator, QPainter, QPen, QColor, QFontDatabase)
from PySide6.QtCore import Qt, QTimer, QRect, QRectF, QPoint, QPointF, QSize, QRegularExpression

from cutie.utils.palette import davis_palette_np
from gui.gui_utils import *
from gui.canvas_geometry import brush_screen_radius, click_markers, fit_ratio
from gui.object_list import build_entries
from gui.object_panel import ObjectPanel, swatch_icon
from gui.screenshot import native_marker_scale, screenshot_paths
from gui.settings_dialog import SettingsDialog
from gui.theme import TOKENS, load_theme, save_theme, stylesheet
from gui.event_log.brush_size import BrushSizeLog, DEBOUNCE_MS
from gui.event_log.events import Playback, Screenshot, SettingsChanged

class OverlayCanvas(QLabel):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        # Cores para as sugestões (Amarelo vibrante por padrão)
        self.pen_candidate = QPen(QColor(255, 255, 0), 2, Qt.PenStyle.DashLine)
        self.pen_hover = QPen(QColor(0, 255, 0), 2, Qt.PenStyle.SolidLine)
        self.hovered_box_idx = -1

    def paintEvent(self, event):
        # 1. Desenha a imagem (Pixmap) original
        super().paintEvent(event)

        # Inicia o Painter logo no começo
        painter = QPainter(self)
        
        # =========================================================
        # 2. Desenha a polyline de contenção do objeto ATUALMENTE ATIVO.
        # Apenas as restrições do curr_object são exibidas — feedback visual
        # distinto por objeto (critério de UI/UX de isolamento).
        # =========================================================
        ctrl = self.controller
        curr_obj = ctrl.curr_object
        anchors_for_curr = ctrl.negative_anchors.get(curr_obj, [])

        # Filtra apenas as âncoras do frame visível agora.
        pts_this_frame: list[tuple[float, float]] = [
            (x, y) for (t, x, y) in anchors_for_curr
            if t == ctrl.curr_ti
        ]

        if pts_this_frame:
            # --- Vértices: "X" vermelho sólido ---
            pen_vertex = QPen(QColor(255, 60, 60), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen_vertex)
            s = 5  # Meia-largura do X

            screen_pts: list[tuple[float, float]] = []
            for (x, y) in pts_this_frame:
                px, py = ctrl.gui.image_pos_to_pixel_pos(x, y)
                screen_pts.append((px, py))
                painter.drawLine(int(px - s), int(py - s), int(px + s), int(py + s))
                painter.drawLine(int(px - s), int(py + s), int(px + s), int(py - s))

            # --- Polyline: linha tracejada ciano conectando os vértices ---
            if len(screen_pts) >= 2:
                pen_line = QPen(QColor(0, 230, 255), 1, Qt.PenStyle.DashLine)
                painter.setPen(pen_line)
                for i in range(len(screen_pts) - 1):
                    x1, y1 = screen_pts[i]
                    x2, y2 = screen_pts[i + 1]
                    painter.drawLine(int(x1), int(y1), int(x2), int(y2))

                # Fecha visualmente o polígono se houver 3+ vértices
                # (conecta o último vértice de volta ao primeiro)
                if len(screen_pts) >= 3:
                    x1, y1 = screen_pts[-1]
                    x2, y2 = screen_pts[0]
                    painter.drawLine(int(x1), int(y1), int(x2), int(y2))

                

        # =========================================================

        # =========================================================
        # 3. Desenha as caixas do YOLO se houverem
        # =========================================================
        if self.controller.show_yolo_suggestions:
            candidates = self.controller.get_current_yolo_candidates()
            if candidates: # Só desenha se a lista não estiver vazia
                for i, box in enumerate(candidates):
                    x1, y1, x2, y2 = box['bbox_xyxy']
                    
                    # Converter coordenadas da imagem real para coordenadas da tela (zoom/scale)
                    sx1, sy1 = self.controller.gui.image_pos_to_pixel_pos(x1, y1)
                    sx2, sy2 = self.controller.gui.image_pos_to_pixel_pos(x2, y2)
                    
                    w = sx2 - sx1
                    h = sy2 - sy1
                    
                    if i == self.hovered_box_idx:
                        painter.setPen(self.pen_hover)
                    else:
                        painter.setPen(self.pen_candidate)
                        
                    painter.drawRect(int(sx1), int(sy1), int(w), int(h))
                    
                    # Opcional: Desenhar o nome da classe
                    painter.drawText(int(sx1), int(sy1) - 5, f"{box['class_name']} ({box['confidence']:.2f})")
            
        self._paint_annotations(painter)
        painter.end()

    MARKER_DIAMETER = 20
    MARKER_ARM = MARKER_DIAMETER * 6.8 / 24  # glyph length, as in the mockup's 24-unit SVG

    def _paint_annotations(self, painter):
        ctrl = self.controller
        gui = ctrl.gui
        if not hasattr(gui, 'image_size'):
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.paint_markers(painter, lambda x, y: QPointF(*gui.image_pos_to_pixel_pos(x, y)))

        cursor = gui.cursor_pos
        if cursor is None:
            return
        if ctrl.app_mode == 'annotation' and ctrl.selection_tool in ('brush', 'eraser'):
            ratio = fit_ratio(gui.image_size.width(), gui.image_size.height(),
                              gui.main_canvas_size.width(), gui.main_canvas_size.height())
            self._draw_brush(painter, cursor, brush_screen_radius(ctrl.brush_size, ratio),
                             ctrl.selection_tool == 'eraser', davis_palette_np[ctrl.curr_object])
        elif ctrl.app_mode == 'connection' and gui.hover_obj is not None:
            self._draw_hover_label(painter, cursor, gui.hover_obj)

    def paint_markers(self, painter, to_point, scale: float = 1.0):
        """Click markers of the active object/frame (annotation mode only); `to_point` maps image
        coordinates to the painter's coordinates and `scale` enlarges the discs."""
        ctrl = self.controller
        if ctrl.app_mode != 'annotation':
            return
        has_clicks = ctrl.object_clicks.get(ctrl.curr_object, {}).get(ctrl.curr_ti)
        has_mask = (bool(has_clicks) and ctrl.curr_mask is not None
                    and bool((ctrl.curr_mask == ctrl.curr_object).any()))
        pos, neg = click_markers(ctrl.object_clicks, ctrl.curr_object, ctrl.curr_ti,
                                 ctrl.gui.reset_click_frames, has_mask)
        for points, color, positive in ((pos, TOKENS['dark']['pos'], True),
                                         (neg, TOKENS['dark']['neg'], False)):
            for x, y in points:
                self._draw_marker(painter, to_point(x, y), QColor(color), positive, scale)

    def _draw_marker(self, painter, center, color, positive, scale=1.0):
        r = self.MARKER_DIAMETER / 2 * scale
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 70))  # soft shadow
        painter.drawEllipse(center + QPointF(0, 1.5 * scale), r + 0.5 * scale, r + 0.5 * scale)
        painter.setPen(QPen(QColor(255, 255, 255), 2 * scale))
        painter.setBrush(color)
        painter.drawEllipse(center, r, r)
        half = self.MARKER_ARM / 2 * scale
        glyph = QPen(QColor(255, 255, 255), 2 * scale)
        glyph.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(glyph)
        painter.drawLine(center + QPointF(-half, 0), center + QPointF(half, 0))
        if positive:
            painter.drawLine(center + QPointF(0, -half), center + QPointF(0, half))

    def _draw_brush(self, painter, center, radius, eraser, rgb):
        if not eraser:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]), 64))
            painter.drawEllipse(center, radius, radius)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0), 3))
        painter.drawEllipse(center, radius, radius)
        top = QPen(QColor(255, 255, 255), 1.5)
        if eraser:
            top.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(top)
        painter.drawEllipse(center, radius, radius)

    def _draw_hover_label(self, painter, cursor, obj_id):
        ctrl = self.controller
        text = f"{obj_id} {ctrl.object_labels.get(obj_id, '')}".strip()
        if obj_id != ctrl.curr_object:
            text += " · click to connect"
        rect = painter.fontMetrics().boundingRect(text).adjusted(-7, -4, 7, 4)
        rect.moveTopLeft((cursor + QPointF(14, 16)).toPoint())
        rect.moveRight(min(rect.right(), self.width() - 2))
        rect.moveBottom(min(rect.bottom(), self.height() - 2))
        rect.moveLeft(max(rect.left(), 2))
        rect.moveTop(max(rect.top(), 2))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 22, 28, 235))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def mouseMoveEvent(self, event):
        # Detectar hover para destacar a caixa
        if self.controller.show_yolo_suggestions:
            mx, my = self.controller.gui.pixel_pos_to_image_pos(event.position().x(), event.position().y())
            self.hovered_box_idx = self.controller.get_box_index_at(mx, my)
            self.update() # Força repaint
        
        # Passa o evento para o pai (GUI) para lidar com a lógica normal
        super().mouseMoveEvent(event)

def _camera_icon(size: int = 18) -> QIcon:
    """Small camera glyph drawn in a neutral grey that reads on both themes."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor('#8b919e'), 1.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(QRectF(1.5, 4.5, size - 3, size - 7), 2.5, 2.5)
    painter.drawRect(QRectF(size * 0.35, 2, size * 0.3, 2.5))
    painter.drawEllipse(QPointF(size / 2, size / 2 + 1.5), size * 0.2, size * 0.2)
    painter.end()
    return QIcon(pixmap)


class GUI(QWidget):
    FORWARD_TEXT = 'Forward ▶'
    BACKWARD_TEXT = '◀ Backward'
    PAUSE_TEXT = '❚❚ Pause'
    MODE_HINTS = {
        'annotation': 'Left click = add · Right click = remove',
        'view': 'Hover = inspect object',
        'connection': 'Click = connect · Ctrl+click = select',
    }

    def __init__(self, controller, cfg: DictConfig) -> None:
        super().__init__()

        # callbacks to be set by the controller
        self.on_mouse_motion_xy = None
        self.click_fn = None
        self._event_brush_size = None  # BrushSizeLog, created on first logged change; log only

        self.controller = controller
        self.cfg = cfg
        self.h = controller.h
        self.w = controller.w
        self.T = controller.T

        # set up the window
        self.setWindowTitle('Annotation Tool')
        self.setGeometry(100, 100, self.w + 200, self.h + 200)
        self.setWindowIcon(QIcon('docs/icon.png'))

        self._list_refresh_pending = False
        self._propagating = False
        self.hover_obj = None      # object under the mouse in Connections mode (read by update_canvas)
        self.cursor_pos = None     # QPointF in canvas coordinates, None when outside
        # (obj, frame) -> (n_pos, n_neg) clicks that existed when that mask was cleared
        self.reset_click_frames: dict[tuple[int, int], tuple[int, int]] = {}
        self._build_actions(controller)
        self._build_widgets(controller, cfg)
        self._build_menus(controller, cfg)
        self._build_layout(controller)
        self._build_shortcuts(controller)

        # timer to play video
        self.timer = QTimer()
        self.timer.setSingleShot(False)
        self.timer.timeout.connect(controller.on_play_video_timer)

        # timer to update GPU usage
        self.gpu_timer = QTimer()
        self.gpu_timer.setSingleShot(False)
        self.gpu_timer.timeout.connect(controller.on_gpu_timer)
        self.gpu_timer.setInterval(2000)
        self.gpu_timer.start()

        self.apply_theme(load_theme())
        self.toggle_mode_ui('annotation')

    # ------------------------------------------------------------------ construction
    def _build_actions(self, controller):
        # Modes: no menu; the segmented control and Ctrl+1/2/3 drive them.
        self.mode_action_group = QActionGroup(self)
        self.mode_action_group.setExclusive(True)
        self.act_annotation = QAction("Annotation", self)
        self.act_annotation.setCheckable(True)
        self.act_annotation.setChecked(True)
        self.act_annotation.setShortcut("Ctrl+1")
        self.act_annotation.triggered.connect(lambda: controller.set_app_mode('annotation'))
        self.act_view = QAction("Visualization", self)
        self.act_view.setCheckable(True)
        self.act_view.setShortcut("Ctrl+2")
        self.act_view.triggered.connect(lambda: controller.set_app_mode('view'))
        self.act_connection = QAction("Connections", self)
        self.act_connection.setCheckable(True)
        self.act_connection.setShortcut("Ctrl+3")
        self.act_connection.triggered.connect(lambda: controller.set_app_mode('connection'))
        for act in (self.act_annotation, self.act_view, self.act_connection):
            self.mode_action_group.addAction(act)
            self.addAction(act)  # keeps the shortcut alive without a menu

        # Selection tools: Click/Brush/Eraser live in Tools; Box (W) only keeps its shortcut.
        self.selection_action_group = QActionGroup(self)
        self.selection_action_group.setExclusive(True)
        self.act_sel_click = QAction("Click", self)
        self.act_sel_click.setCheckable(True)
        self.act_sel_click.setChecked(True)
        self.act_sel_click.setShortcut("Q")
        self.act_sel_click.triggered.connect(lambda: controller.set_selection_tool('click'))
        self.act_sel_bbox = QAction("Box", self)
        self.act_sel_bbox.setCheckable(True)
        self.act_sel_bbox.setShortcut("W")
        self.act_sel_bbox.triggered.connect(lambda: controller.set_selection_tool('bbox'))
        self.act_sel_brush = QAction("Brush", self)
        self.act_sel_brush.setCheckable(True)
        self.act_sel_brush.setShortcut("E")
        self.act_sel_brush.triggered.connect(lambda: controller.set_selection_tool('brush'))
        self.act_sel_eraser = QAction("Eraser", self)
        self.act_sel_eraser.setCheckable(True)
        self.act_sel_eraser.setShortcut("R")
        self.act_sel_eraser.triggered.connect(lambda: controller.set_selection_tool('eraser'))
        for act in (self.act_sel_click, self.act_sel_bbox, self.act_sel_brush, self.act_sel_eraser):
            self.selection_action_group.addAction(act)
        self.addAction(self.act_sel_bbox)

        # Click model: RITM in-process, SAM models through servers/sam_server (Model AI menu)
        self.model_actions = self._exclusive_actions(
            {'RITM': "RITM (local)", 'SAM3': "SAM 3 (server)", 'SAM2.1': "SAM 2.1 (server)"},
            controller.set_segmentation_model)
        self.propagator_actions = self._exclusive_actions(
            {'Cutie': "Cutie (local)", 'SAM3': "SAM 3 (server)"}, controller.set_propagator)
        self.propagator_actions['Cutie'].setChecked(True)
        self.act_ritm = self.model_actions['RITM']
        self.act_ritm.setChecked(True)

        self.act_configure_scale = QAction("Configure scale…", self)
        self.act_configure_scale.triggered.connect(controller.on_configure_scale)

        self.act_load_yolo = QAction("Load YOLO JSON…", self)
        self.act_load_yolo.triggered.connect(controller.on_load_yolo_json)
        self.act_toggle_yolo = QAction("Show suggestions", self)
        self.act_toggle_yolo.setCheckable(True)
        self.act_toggle_yolo.setChecked(True)
        self.act_toggle_yolo.toggled.connect(controller.on_toggle_yolo)

    def _build_widgets(self, controller, cfg):
        # Brush/eraser size (shared by both tools), mirrored by a slider in the brush bar.
        self.brush_size_dial, self.brush_size_layout = create_parameter_box(
            1, 200, 'Brush size', step=1, callback=self.on_brush_size_change)
        self.brush_size_dial.setSuffix(" px")
        self.brush_size_dial.blockSignals(True)
        self.brush_size_dial.setValue(10)
        self.brush_size_dial.blockSignals(False)
        self.brush_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_size_slider.setRange(1, 200)
        self.brush_size_slider.setValue(10)
        self.brush_size_slider.setFixedWidth(160)
        self.brush_size_slider.valueChanged.connect(self.brush_size_dial.setValue)
        self.brush_size_dial.valueChanged.connect(self._sync_brush_slider)

        self.play_button = QPushButton('▶')
        self.play_button.setToolTip("Play video")
        self.play_button.clicked.connect(self.on_play_video)

        self.undo_button = QPushButton("Undo (Ctrl+Z)")
        self.undo_button.clicked.connect(controller.on_undo_delete)

        self.commit_button = QPushButton('Commit to permanent memory')
        self.commit_button.clicked.connect(controller.on_commit)

        # TODO: Decide whether Auto-Init Frame (YOLO) is dead code or future work
        self.init_frame_button = QPushButton('Auto-Init Frame (YOLO)')
        self.init_frame_button.clicked.connect(controller.on_init_frame_from_yolo)
        self.init_frame_button.setToolTip("Automatically generates masks for all YOLO detections in this frame")

        self.propagate_forward_selected_button = QPushButton('Selected only ▶')
        self.propagate_forward_selected_button.clicked.connect(controller.on_propagate_forward_selected)
        self.propagate_forward_selected_button.setToolTip("Propagate forward only the selected object's mask")

        self.export_video_button = QPushButton('Export as video')
        self.export_video_button.clicked.connect(controller.on_export_visualization)
        self.export_binary_button = QPushButton('Export binary masks')
        self.export_binary_button.clicked.connect(controller.on_export_binary)

        self.forward_run_button = QPushButton(self.FORWARD_TEXT)
        self.forward_run_button.setProperty("primary", True)
        self.forward_run_button.setToolTip("Propagate forward (F)")
        self.forward_run_button.clicked.connect(controller.on_forward_propagation)

        self.backward_run_button = QPushButton(self.BACKWARD_TEXT)
        self.backward_run_button.setToolTip("Propagate backward (B)")
        self.backward_run_button.clicked.connect(controller.on_backward_propagation)

        # universal progressbar (shown during propagation and other long tasks)
        self.progressbar = QProgressBar()
        self.progressbar.setMinimum(0)
        self.progressbar.setMaximum(100)
        self.progressbar.setValue(0)
        self.progressbar.setTextVisible(False)
        self.progressbar.setVisible(False)

        self.reset_frame_button = QPushButton('Clear frame')
        self.reset_frame_button.clicked.connect(self._on_clear_frame)
        self.reset_object_button = QPushButton('Clear object')
        self.reset_object_button.clicked.connect(self._on_clear_object)

        self.remove_object_button = QPushButton('Remove object (all frames)')
        self.remove_object_button.clicked.connect(self._confirm_remove_object)

        # frame field: the controller writes and parses "a / b" here
        self.lcd = QLineEdit()
        self.lcd.setObjectName("frameField")
        self.lcd.setMaximumHeight(28)
        self.lcd.setFixedWidth(110)
        self.lcd.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lcd.setToolTip("Type a frame number and press Enter")
        self.lcd.setText('{: 5d} / {: 5d}'.format(0, controller.T - 1))
        self.lcd.returnPressed.connect(controller.on_jump_to_frame)

        # current object id (hidden; the object list replaces it)
        self.object_dial = QSpinBox()
        self.object_dial.setReadOnly(False)
        self.object_dial.setMinimum(1)
        self.object_dial.setMaximum(controller.num_objects)
        self.object_dial.editingFinished.connect(controller.on_object_dial_change)

        self.add_object_button = QPushButton("＋ New object")
        self.add_object_button.clicked.connect(controller.on_add_object)

        self.object_color = QLabel()
        self.object_color.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.frame_name = QLabel()

        self.object_label_edit = QLineEdit()
        self.object_label_edit.setPlaceholderText("Class…")
        self.object_label_edit.editingFinished.connect(controller.on_label_changed)
        self.object_label_edit.editingFinished.connect(self.refresh_object_list)

        self.object_model_edit = QLineEdit()
        self.object_model_edit.setPlaceholderText("Model family…")
        self.object_model_edit.editingFinished.connect(controller.on_model_changed)

        self.object_size_edit = QLineEdit()
        self.object_size_edit.setPlaceholderText("DN…")
        self.object_size_edit.editingFinished.connect(controller.on_size_changed)

        self.reference_checkbox = QCheckBox("Reference")
        self.reference_checkbox.stateChanged.connect(controller.on_reference_changed)

        self.inverted_checkbox = QCheckBox("Inverted")
        self.inverted_checkbox.stateChanged.connect(controller.on_inverted_changed)

        # timeline slider
        self.tl_slider = QSlider(Qt.Orientation.Horizontal)
        self.tl_slider.valueChanged.connect(controller.on_slider_update)
        self.tl_slider.setMinimum(0)
        self.tl_slider.setMaximum(controller.T - 1)
        self.tl_slider.setValue(0)

        # visualization / export settings
        self.combo = QComboBox(self)
        for name in ("mask", "davis", "fade", "light", "popup", "layer", "rgba"):
            self.combo.addItem(name)
        self.combo.setCurrentText('davis')
        self.combo.currentTextChanged.connect(controller.set_vis_mode)

        self.save_visualization_combo = QComboBox(self)
        self.save_visualization_combo.addItem("None")
        self.save_visualization_combo.addItem("Always")
        self.save_visualization_combo.addItem("Propagation only (higher quality)")
        self.save_visualization_combo.currentTextChanged.connect(
            controller.on_set_save_visualization_mode)

        self.save_soft_mask_checkbox = QCheckBox(self)
        self.save_soft_mask_checkbox.toggled.connect(controller.on_save_soft_mask_toggle)
        self.save_soft_mask_checkbox.setChecked(False)

        self.fps_dial = QSpinBox()
        self.fps_dial.setReadOnly(False)
        self.fps_dial.setMinimum(1)
        self.fps_dial.setMaximum(60)
        self.fps_dial.setValue(cfg['output_fps'])
        self.fps_dial.editingFinished.connect(controller.on_fps_dial_change)

        self.bitrate_dial = QSpinBox()
        self.bitrate_dial.setReadOnly(False)
        self.bitrate_dial.setMinimum(1)
        self.bitrate_dial.setMaximum(100)
        self.bitrate_dial.setValue(cfg['output_bitrate'])
        self.bitrate_dial.editingFinished.connect(controller.on_bitrate_dial_change)

        # Main canvas
        self.main_canvas = OverlayCanvas(controller)
        self.main_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.main_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_canvas.setMinimumSize(100, 100)
        self.main_canvas.mousePressEvent = self.on_mouse_press
        self.main_canvas.mouseMoveEvent = self.on_mouse_motion
        self.main_canvas.setMouseTracking(True)  # Required for all-time tracking
        self.main_canvas.mouseReleaseEvent = self.on_mouse_release
        self.main_canvas.leaveEvent = self._on_canvas_leave

        self.rubber_band = QRubberBand(QRubberBand.Rectangle, self.main_canvas)
        self.origin_mouse_pos = QPoint()

        # clearing memory (hidden; reached through the Advanced menu)
        self.clear_all_mem_button = QPushButton('Reset all memory')
        self.clear_all_mem_button.clicked.connect(controller.on_clear_memory)
        self.clear_non_perm_mem_button = QPushButton('Reset non-permanent memory')
        self.clear_non_perm_mem_button.clicked.connect(controller.on_clear_non_permanent_memory)

        # memory / GPU usage
        self.perm_mem_gauge, self.perm_mem_gauge_layout = create_gauge('Permanent memory')
        self.work_mem_gauge, self.work_mem_gauge_layout = create_gauge('Working memory')
        self.long_mem_gauge, self.long_mem_gauge_layout = create_gauge('Long-term memory')
        self.gpu_mem_gauge, self.gpu_mem_gauge_layout = create_gauge(
            'GPU memory (all processes, cached)')
        self.torch_mem_gauge, self.torch_mem_gauge_layout = create_gauge(
            'GPU memory (torch, uncached)')

        # Cutie memory parameters
        self.work_mem_min, self.work_mem_min_layout = create_parameter_box(
            1, 100, 'Min. working memory frames', callback=controller.on_work_min_change)
        self.work_mem_max, self.work_mem_max_layout = create_parameter_box(
            2, 100, 'Max. working memory frames', callback=controller.on_work_max_change)
        self.long_mem_max, self.long_mem_max_layout = create_parameter_box(
            1000, 100000, 'Max. long-term memory size', step=1000,
            callback=controller.update_config)
        self.mem_every_box, self.mem_every_box_layout = create_parameter_box(
            1, 100, 'Memory frame every (r)', callback=controller.update_config)

        # import mask/layer (hidden)
        self.import_mask_button = QPushButton('Import mask')
        self.import_mask_button.clicked.connect(controller.on_import_mask)
        self.import_layer_button = QPushButton('Import layer')
        self.import_layer_button.clicked.connect(controller.on_import_layer)

        # log console (Help → Show log console)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setFixedHeight(110)
        self.console.setVisible(False)

        # tips (Help → Tips & shortcuts)
        self.tips = QTextEdit()
        self.tips.setReadOnly(True)
        self.tips.setTextInteractionFlags(Qt.NoTextInteraction)
        with open(Path(__file__).parent / 'TIPS.md', 'r') as f:
            self.tips.setMarkdown(f.read())

        self.fast_click_checkbox = QCheckBox("Fast click mode")
        self.fast_click_checkbox.setChecked(False)
        self.fast_click_checkbox.setToolTip(
            "Disables f-BRS and horizontal flip in RITM for faster clicks, "
            "with a slight loss of precision.")
        self.fast_click_checkbox.stateChanged.connect(controller.on_fast_click_toggled)

        # connections
        self.conn_combo = QComboBox()  # hidden; on_mouse_press checks its popup
        self.conn_add_button = QPushButton("Add")
        self.conn_add_button.clicked.connect(self._on_add_connection_clicked)
        self.conn_add_pipe_button = QPushButton("＋ Pipe")
        self.conn_add_pipe_button.clicked.connect(
            lambda: controller.on_add_abstract_connection("pipe"))
        self.conn_add_none_button = QPushButton("＋ None")
        self.conn_add_none_button.clicked.connect(
            lambda: controller.on_add_abstract_connection("none"))
        self.conn_max_spinbox = QSpinBox()
        self.conn_max_spinbox.setMinimum(0)
        self.conn_max_spinbox.setMaximum(4)
        self.conn_max_spinbox.setFixedWidth(60)
        self.conn_max_spinbox.valueChanged.connect(controller.on_possible_connections_changed)
        self.conn_max_spinbox.valueChanged.connect(self._update_conn_count)
        self._conn_total = 0

        # Widgets the controller still drives but the layout no longer shows.
        self._hidden_holder = QWidget(self)
        self._hidden_holder.setVisible(False)
        for widget in (self.undo_button, self.commit_button, self.init_frame_button,
                       self.export_video_button, self.export_binary_button,
                       self.remove_object_button, self.add_object_button,
                       self.object_dial, self.object_color,
                       self.frame_name, self.reference_checkbox, self.inverted_checkbox,
                       self.clear_all_mem_button, self.clear_non_perm_mem_button,
                       self.import_mask_button, self.import_layer_button,
                       self.fast_click_checkbox, self.conn_combo, self.conn_add_button):
            widget.setParent(self._hidden_holder)

    def _build_menus(self, controller, cfg):
        self.menu_bar = QMenuBar(self)

        self.menu_workspace = self.menu_bar.addMenu("Workspace")
        act_name = self.menu_workspace.addAction(str(cfg["workspace"]))
        act_name.setEnabled(False)
        act_name.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.menu_workspace.addSeparator()
        self.menu_workspace.addAction(self.act_configure_scale)
        self.menu_workspace.addSeparator()
        act_quit = self.menu_workspace.addAction("Quit")
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)

        self.menu_object = self.menu_bar.addMenu("Object")
        self.menu_object.addAction("New object").triggered.connect(self.add_object_button.click)
        self._add_danger_action(self.menu_object, "Remove object (all frames)…",
                                self._confirm_remove_object)

        self.menu_tools = self.menu_bar.addMenu("Tools")
        for act in (self.act_sel_click, self.act_sel_brush, self.act_sel_eraser):
            self.menu_tools.addAction(act)

        self.menu_model = self.menu_bar.addMenu("Model AI")
        self.menu_model.addSection("Click segmentation")
        self.menu_model.addActions(list(self.model_actions.values()))
        self.menu_model.addSection("Propagation")
        self.menu_model.addActions(list(self.propagator_actions.values()))
        self.menu_model.addSeparator()
        self.menu_model.addAction("SAM server settings…").triggered.connect(
            lambda: self.open_settings("SAM server"))
        self.menu_model.addAction("Stop SAM server").triggered.connect(
            controller.stop_sam_server)

        self.menu_export = self.menu_bar.addMenu("Export")
        self.menu_export.addAction("Binary masks…").triggered.connect(
            self.export_binary_button.click)
        self.menu_export.addAction("Visualization video…").triggered.connect(
            self.export_video_button.click)
        self.menu_export.addSeparator()
        self.menu_export.addAction("Export settings…").triggered.connect(
            lambda: self.open_settings("Export"))

        self.menu_advanced = self.menu_bar.addMenu("Advanced")
        self.act_commit = self.menu_advanced.addAction("Commit to permanent memory")
        self.act_commit.setShortcut("C")
        self.act_commit.triggered.connect(controller.on_commit)
        act_settings = self.menu_advanced.addAction("Environment settings…")
        act_settings.setShortcut("Ctrl+,")
        act_settings.triggered.connect(lambda: self.open_settings())
        self.act_memory_monitor = self.menu_advanced.addAction("Show memory monitor")
        self.act_memory_monitor.setCheckable(True)
        self.act_memory_monitor.toggled.connect(self._toggle_memory_monitor)
        self.menu_advanced.addSeparator()
        self.menu_advanced.addAction("Reset non-permanent memory").triggered.connect(
            self.clear_non_perm_mem_button.click)
        self._add_danger_action(self.menu_advanced, "Reset all memory",
                                self.clear_all_mem_button.click)

        self.menu_help = self.menu_bar.addMenu("Help")
        act_tips = self.menu_help.addAction("Tips && shortcuts")
        act_tips.setShortcut("F1")
        act_tips.triggered.connect(self._show_tips)
        self.act_show_console = self.menu_help.addAction("Show log console")
        self.act_show_console.setCheckable(True)
        self.act_show_console.toggled.connect(self.console.setVisible)

        # YOLO menu stays hidden, as before
        self.menu_yolo = self.menu_bar.addMenu("YOLO")
        self.menu_yolo.addAction(self.act_load_yolo)
        self.menu_yolo.addAction(self.act_toggle_yolo)
        self.menu_yolo.menuAction().setVisible(False)

    def _add_danger_action(self, menu, text, slot):
        """Menu entry drawn in the danger colour (QSS cannot colour a single QAction)."""
        label = QLabel(text)
        label.setObjectName("dangerItem")
        action = QWidgetAction(menu)
        action.setDefaultWidget(label)
        action.triggered.connect(slot)

        def on_release(_event):
            menu.hide()
            action.trigger()

        label.mouseReleaseEvent = on_release
        menu.addAction(action)
        return action

    def _build_layout(self, controller):
        # --- top bar: mode switch, hint, theme toggle
        self.mode_segmented = QWidget()
        self.mode_segmented.setObjectName("segmented")
        seg_layout = QHBoxLayout(self.mode_segmented)
        seg_layout.setContentsMargins(2, 2, 2, 2)
        seg_layout.setSpacing(2)
        self.mode_annotation_button = QPushButton("Annotation")
        self.mode_connection_button = QPushButton("Connections")
        self.mode_button_group = QButtonGroup(self)
        for button, mode in ((self.mode_annotation_button, 'annotation'),
                             (self.mode_connection_button, 'connection')):
            button.setCheckable(True)
            button.clicked.connect(functools.partial(controller.set_app_mode, mode))
            self.mode_button_group.addButton(button)
            seg_layout.addWidget(button)
        self.mode_annotation_button.setToolTip("Ctrl+1")
        self.mode_connection_button.setToolTip("Ctrl+3")

        self.mode_hint = QLabel()
        self.mode_hint.setObjectName("hint")
        self.theme_button = QPushButton("◐")
        self.theme_button.setToolTip("Toggle light/dark theme")
        self.theme_button.setFixedWidth(36)
        self.theme_button.clicked.connect(self.toggle_theme)
        self.screenshot_button = QPushButton()
        self.screenshot_button.setIcon(_camera_icon())
        self.screenshot_button.setToolTip(
            "Save screenshots: full-resolution canvas, inspector and window "
            "(2×) to <workspace>/screenshots")
        self.screenshot_button.setFixedWidth(36)
        self.screenshot_button.clicked.connect(self.save_screenshots)

        topbar = QHBoxLayout()
        topbar.addWidget(self.mode_segmented)
        topbar.addSpacing(12)
        topbar.addWidget(self.mode_hint)
        topbar.addStretch(1)
        topbar.addWidget(self.screenshot_button)
        topbar.addWidget(self.theme_button)

        # --- left vertical toolbar
        self.toolbar = QWidget()
        self.toolbar.setObjectName("toolbar")
        tb_layout = QVBoxLayout(self.toolbar)
        tb_layout.setContentsMargins(4, 4, 4, 4)
        self.tool_buttons = {}
        for act, glyph, key in ((self.act_sel_click, "◉", "Q"), (self.act_sel_brush, "✎", "E"),
                                (self.act_sel_eraser, "⌫", "R")):
            button = QToolButton()
            button.setText(f"{glyph}\n{key}")
            button.setToolTip(f"{act.text()} ({key})")
            button.setCheckable(True)
            button.setFixedSize(44, 48)
            button.clicked.connect(act.trigger)
            button.clicked.connect(self._sync_tool_ui)  # re-check if the active tool was clicked
            act.toggled.connect(self._sync_tool_ui)
            self.tool_buttons[act] = button
            tb_layout.addWidget(button)
        tb_layout.addStretch(1)
        self.act_sel_bbox.toggled.connect(self._sync_tool_ui)

        # --- brush options bar (above the canvas, never over it)
        self.brush_bar = QWidget()
        self.brush_bar.setObjectName("panel")
        bb = QHBoxLayout(self.brush_bar)
        bb.setContentsMargins(10, 4, 10, 4)
        self.brush_tool_label = QLabel()
        self.brush_tool_label.setObjectName("strong")
        self.brush_obj_swatch = QLabel()
        self.brush_obj_swatch.setFixedSize(12, 12)
        self.brush_obj_label = QLabel()
        bb.addWidget(self.brush_tool_label)
        bb.addSpacing(12)
        bb.addWidget(self.brush_obj_swatch)
        bb.addWidget(self.brush_obj_label)
        bb.addSpacing(16)
        bb.addWidget(QLabel("Size"))
        bb.addWidget(self.brush_size_slider)
        bb.addWidget(self.brush_size_dial)
        brackets = QLabel("[ ]")
        brackets.setObjectName("muted")
        brackets.setToolTip("[ and ] change the size")
        bb.addWidget(brackets)
        bb.addStretch(1)

        center = QVBoxLayout()
        center.setSpacing(6)
        center.addWidget(self.brush_bar)
        center.addWidget(self.main_canvas, 1)

        # --- inspector
        self.object_panel = ObjectPanel()
        self.object_panel.setFixedWidth(290)
        self.object_panel.object_activated.connect(
            functools.partial(controller.hit_number_key, origin='list'))
        self.object_panel.connect_requested.connect(self._connect_from_list)
        self.object_panel.new_button.clicked.connect(self.add_object_button.click)

        active_header = QHBoxLayout()
        self.active_swatch = QLabel()
        self.active_swatch.setFixedSize(14, 14)
        self.active_title = QLabel()
        self.active_title.setObjectName("strong")
        active_header.addWidget(self.active_swatch)
        active_header.addWidget(self.active_title)
        active_header.addStretch(1)
        props = QFormLayout()
        props.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        props.setFormAlignment(Qt.AlignmentFlag.AlignLeft)
        props.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        props.addRow("Class", self.object_label_edit)
        props.addRow("Model family", self.object_model_edit)
        props.addRow("DN", self.object_size_edit)
        clear_row = QHBoxLayout()
        clear_row.addWidget(self.reset_object_button)
        clear_row.addWidget(self.reset_frame_button)
        self.object_panel.props_layout.addLayout(active_header)
        self.object_panel.props_layout.addLayout(props)
        self.object_panel.props_layout.addLayout(clear_row)

        abstract_row = QHBoxLayout()
        abstract_row.addWidget(self.conn_add_pipe_button)
        abstract_row.addWidget(self.conn_add_none_button)
        max_row = QHBoxLayout()
        max_row.addWidget(QLabel("Max connections"))
        max_row.addStretch(1)
        max_row.addWidget(self.conn_max_spinbox)
        self.object_panel.conn_actions_layout.addLayout(abstract_row)
        self.object_panel.conn_actions_layout.addLayout(max_row)

        # memory monitor (Advanced → Show memory monitor), collapsed by default
        self.memory_monitor = QWidget()
        self.memory_monitor.setObjectName("panel")
        self.memory_monitor_layout = QVBoxLayout(self.memory_monitor)
        self.memory_monitor_layout.addWidget(QLabel("Memory"))
        self.memory_monitor.setVisible(False)

        right = QVBoxLayout()
        right.addWidget(self.object_panel, 1)
        right.addWidget(self.memory_monitor)

        body = QHBoxLayout()
        body.addWidget(self.toolbar)
        body.addLayout(center, 1)
        body.addLayout(right)

        # --- footer
        timeline_row = QHBoxLayout()
        timeline_row.addWidget(self.play_button)
        timeline_row.addWidget(self.lcd)
        timeline_row.addWidget(self.tl_slider, 1)

        self.propagate_row = QWidget()
        prop = QHBoxLayout(self.propagate_row)
        prop.setContentsMargins(0, 0, 0, 0)
        prop.addStretch(1)
        prop_label = QLabel("PROPAGATE")
        prop_label.setObjectName("sectionTitle")
        prop.addWidget(prop_label)
        prop.addWidget(self.backward_run_button)
        prop.addWidget(self.propagate_forward_selected_button)
        prop.addWidget(self.forward_run_button)

        layout = QVBoxLayout()
        layout.setMenuBar(self.menu_bar)
        layout.addLayout(topbar)
        layout.addLayout(body, 1)
        layout.addLayout(timeline_row)
        layout.addWidget(self.propagate_row)
        layout.addWidget(self.progressbar)
        layout.addWidget(self.console)
        layout.setContentsMargins(8, 4, 8, 8)
        self.setLayout(layout)

        self._build_settings_dialog(controller)

    def _build_settings_dialog(self, controller):
        def page(*layouts):
            widget = QWidget()
            box = QVBoxLayout(widget)
            for item in layouts:
                box.addLayout(item)
            box.addStretch(1)
            return widget, box

        # Memory gauges are wrapped so they can move between this page and the monitor.
        self._memory_gauges = []
        for gauge_layout in (self.perm_mem_gauge_layout, self.work_mem_gauge_layout,
                             self.long_mem_gauge_layout):
            holder = QWidget()
            gauge_layout.setContentsMargins(0, 0, 0, 0)
            holder.setLayout(gauge_layout)
            self._memory_gauges.append(holder)
        self._memory_gauges_slot = QVBoxLayout()
        memory_page, _ = page(self.work_mem_min_layout, self.work_mem_max_layout,
                              self.long_mem_max_layout, self.mem_every_box_layout,
                              self._memory_gauges_slot)
        self._place_memory_gauges(self._memory_gauges_slot)

        export_form = QFormLayout()
        export_form.addRow("Visualization", self.combo)
        export_form.addRow("Save visualization", self.save_visualization_combo)
        export_form.addRow("Save soft mask", self.save_soft_mask_checkbox)
        export_form.addRow("FPS", self.fps_dial)
        export_form.addRow("Bitrate (Mbps)", self.bitrate_dial)
        export_page, _ = page(export_form)

        scale_button = QPushButton("Configure scale…")
        scale_button.clicked.connect(controller.on_configure_scale)
        scale_row = QHBoxLayout()
        scale_row.addWidget(scale_button)
        scale_row.addStretch(1)
        workspace_page, _ = page(scale_row)

        resources_page, _ = page(self.gpu_mem_gauge_layout, self.torch_mem_gauge_layout)

        sam_page, _ = page(self._build_sam_server_form(controller))

        self.settings_dialog = SettingsDialog(self, [("Memory (Cutie)", memory_page),
                                                     ("Export", export_page),
                                                     ("Workspace", workspace_page),
                                                     ("Resources (GPU)", resources_page),
                                                     ("SAM server", sam_page)])

    def _build_sam_server_form(self, controller):
        settings = controller.sam_settings
        form = QFormLayout()
        env_edit = QLineEdit(settings.env)
        env_edit.setToolTip("Conda env with sam3 / sam2 installed (servers/sam_server/"
                            "environment.yml)")
        env_edit.editingFinished.connect(
            lambda: controller.update_sam_settings(env=env_edit.text().strip()))
        port_spin = QSpinBox()
        port_spin.setRange(1024, 65535)
        port_spin.setValue(settings.port)
        port_spin.editingFinished.connect(
            lambda: controller.update_sam_settings(port=port_spin.value()))
        autostart = QCheckBox("Start the server when a SAM model is picked")
        autostart.setChecked(settings.autostart)
        autostart.toggled.connect(lambda on: controller.update_sam_settings(autostart=on))
        sam3_edit = QLineEdit(settings.sam3_checkpoint)
        sam3_edit.setPlaceholderText("empty = Hugging Face facebook/sam3 (cached)")
        sam3_edit.editingFinished.connect(
            lambda: controller.update_sam_settings(sam3_checkpoint=sam3_edit.text().strip()))
        sam2_edit = QLineEdit(settings.sam2_checkpoint)
        sam2_edit.editingFinished.connect(
            lambda: controller.update_sam_settings(sam2_checkpoint=sam2_edit.text().strip()))
        log_label = QLabel(controller.sam_server.log_path)
        log_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("Conda env", env_edit)
        form.addRow("Port", port_spin)
        form.addRow("", autostart)
        form.addRow("SAM 3 weights", sam3_edit)
        form.addRow("SAM 2.1 weights", sam2_edit)
        form.addRow("Server log", log_label)
        return form

    def _exclusive_actions(self, texts: dict, callback) -> dict:
        group = QActionGroup(self)
        actions = {}
        for key, text in texts.items():
            act = actions[key] = group.addAction(text)
            act.setCheckable(True)
            act.setData(text)
            act.triggered.connect(lambda _=False, k=key: callback(k))
        return actions

    def sync_model_menu(self, clicker: str, propagator: str, starting: dict):
        """Check the active models; ``starting`` maps a role to the choice being started."""
        for role, active, actions in (('clicker', clicker, self.model_actions),
                                      ('propagator', propagator, self.propagator_actions)):
            for key, act in actions.items():
                act.setText(act.data() + (" — starting…" if key == starting.get(role) else ""))
                act.setChecked(key == active)

    def _build_shortcuts(self, controller):
        QShortcut(QKeySequence(Qt.Key.Key_BracketLeft), self).activated.connect(
            lambda: self._change_brush_size(-5))
        QShortcut(QKeySequence(Qt.Key.Key_BracketRight), self).activated.connect(
            lambda: self._change_brush_size(+5))
        QShortcut(QKeySequence("Ctrl+Shift+X"), self).activated.connect(
            controller.on_clear_polyline)
        QShortcut(QKeySequence(Qt.Key.Key_P), self).activated.connect(
            controller.on_apply_polyline_to_current_frame)
        QShortcut(QKeySequence(Qt.Key.Key_O), self).activated.connect(
            controller.on_apply_exclusion_polygon)

        # Objects shortcuts
        for i in range(1, controller.num_objects + 1):
            QShortcut(QKeySequence(str(i)), self).activated.connect(functools.partial(controller.hit_number_key, i, origin='key'))

        # next/prev frame shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_Left), self).activated.connect(controller.on_prev_frame)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self).activated.connect(controller.on_next_frame)

        # +/- 10 frames shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_Left | Qt.KeyboardModifier.ShiftModifier),
                    self).activated.connect(functools.partial(controller.on_prev_frame, 10))
        QShortcut(QKeySequence(Qt.Key.Key_Right | Qt.KeyboardModifier.ShiftModifier),
                    self).activated.connect(functools.partial(controller.on_next_frame, 10))

        # first/last frame shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_Left | Qt.KeyboardModifier.AltModifier),
                    self).activated.connect(functools.partial(controller.on_prev_frame, 999999))
        QShortcut(QKeySequence(Qt.Key.Key_Right | Qt.KeyboardModifier.AltModifier),
                    self).activated.connect(functools.partial(controller.on_next_frame, 999999))

        # Undo
        self.undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self.undo_shortcut.activated.connect(controller.on_undo_delete)

        # propagate forward/backward/pause shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_F), self).activated.connect(controller.on_forward_propagation)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self).activated.connect(controller.on_forward_propagation)
        QShortcut(QKeySequence(Qt.Key.Key_B), self).activated.connect(controller.on_backward_propagation)
        # C (commit) and Ctrl+Q (quit) are menu-action shortcuts.

    # ------------------------------------------------------------------ chrome helpers
    def apply_theme(self, theme: str):
        QApplication.instance().setStyleSheet(stylesheet(theme))
        self.theme = theme
        save_theme(theme)

    def toggle_theme(self):
        event_old = self.theme
        self.apply_theme('light' if self.theme == 'dark' else 'dark')
        self.controller._log(lambda: self.controller._setting_changed('theme', event_old,
                                                                      self.theme))

    def refresh_object_list(self):
        """Coalesced: the controller often calls several update_* in a row (e.g. hit_number_key)."""
        if not self._list_refresh_pending:
            self._list_refresh_pending = True
            QTimer.singleShot(0, self._refresh_object_list_now)

    def _refresh_object_list_now(self):
        self._list_refresh_pending = False
        ctrl = self.controller
        entries = build_entries(ctrl.num_objects, getattr(ctrl, 'object_labels', {}),
                                getattr(ctrl, 'object_connections', {}), ctrl.curr_object,
                                davis_palette_np)
        self.object_panel.refresh(entries, ctrl.curr_object)

    def open_settings(self, page: str = "Memory (Cutie)"):
        if not self.memory_monitor.isVisible():
            self._place_memory_gauges(self._memory_gauges_slot)
        self.settings_dialog.show_page(page)
        self.controller._log(lambda: self.controller._emit(
            SettingsChanged(field='settings_dialog', old=None, new=str(page))))

    def _place_memory_gauges(self, layout):
        for holder in self._memory_gauges:
            layout.addWidget(holder)  # reparents

    def _toggle_memory_monitor(self, visible: bool):
        self._place_memory_gauges(self.memory_monitor_layout if visible
                                  else self._memory_gauges_slot)
        self.memory_monitor.setVisible(visible)

    def save_screenshots(self):
        ctrl = self.controller
        folder = Path(self.cfg['workspace']) / 'screenshots'
        folder.mkdir(parents=True, exist_ok=True)
        paths = screenshot_paths(folder, ctrl.curr_ti, ctrl.curr_object, ctrl.app_mode)
        images = {'canvas': self._native_canvas_image(),
                  'inspector': self._render_hidpi(self.object_panel),
                  'window': self._render_hidpi(self)}
        failed = [part for part, image in images.items() if not image.save(str(paths[part]))]
        self.controller._log(lambda: self.controller._emit(Screenshot(
            paths={part: str(paths[part]) for part in images if part not in failed},
            frame=int(ctrl.curr_ti), obj=int(ctrl.curr_object), failed=list(failed))))
        message = (f"Could not save {', '.join(failed)} screenshot(s) to {folder}" if failed else
                   f"Saved {paths['canvas'].stem.removesuffix('_canvas')}_* to {folder}")
        self.text(message)
        QToolTip.showText(self.screenshot_button.mapToGlobal(QPoint(0, 40)), message,
                          self.screenshot_button)

    def _native_canvas_image(self) -> QImage:
        """The displayed frame (masks or Spotlight) at full resolution, with click markers."""
        arr = np.ascontiguousarray(self._canvas_array)
        height, width = arr.shape[:2]
        image = QImage(arr.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
        ratio = fit_ratio(width, height, self.main_canvas_size.width(),
                          self.main_canvas_size.height())
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.main_canvas.paint_markers(painter, QPointF, native_marker_scale(ratio))
        painter.end()
        return image

    @staticmethod
    def _render_hidpi(widget, scale: int = 2) -> QPixmap:
        pixmap = QPixmap(widget.size() * scale)
        pixmap.setDevicePixelRatio(scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        widget.render(pixmap)
        return pixmap

    def _show_tips(self):
        if not hasattr(self, '_tips_dialog'):
            self._tips_dialog = QDialog(self)
            self._tips_dialog.setWindowTitle("Tips & shortcuts")
            self._tips_dialog.resize(560, 640)
            QVBoxLayout(self._tips_dialog).addWidget(self.tips)
        self._tips_dialog.show()
        self._tips_dialog.raise_()

    def _confirm_remove_object(self):
        if not self.remove_object_button.isEnabled():
            return
        answer = QMessageBox.question(
            self, "Remove object",
            f"Remove object {self.controller.curr_object} from all frames?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Yes:
            self.controller.on_remove_object_all_frames()
        else:
            self.controller._log(lambda: self.controller._object_removal_cancelled(
                self.controller.curr_object, 'gui_dialog'))

    def _mark_clicks_reset(self, objects, frame):
        clicks = self.controller.object_clicks
        for obj in objects:
            entry = clicks.get(obj, {}).get(frame)
            if entry is not None:
                self.reset_click_frames[(obj, frame)] = (len(entry.get('pos', [])),
                                                         len(entry.get('neg', [])))

    def _on_clear_frame(self):
        # on_reset_mask wipes every object in the current frame
        self._mark_clicks_reset(list(self.controller.object_clicks), self.controller.curr_ti)
        self.controller.on_reset_mask()

    def _on_clear_object(self):
        # on_reset_object wipes the active object in the current frame only
        self._mark_clicks_reset([self.controller.curr_object], self.controller.curr_ti)
        self.controller.on_reset_object()

    def _set_hover(self, obj_id):
        if obj_id != self.hover_obj:
            self.hover_obj = obj_id
            self.controller.update_canvas()  # Spotlight redraws the hover outline

    def _on_canvas_leave(self, event):
        self.cursor_pos = None
        self._set_hover(None)
        self.main_canvas.update()

    def _connect_from_list(self, peer_id: int):
        self.controller.on_add_connection(peer_id)
        self.controller.show_current_frame()

    def _sync_brush_slider(self, value: int):
        self.brush_size_slider.blockSignals(True)
        self.brush_size_slider.setValue(value)
        self.brush_size_slider.blockSignals(False)

    def _sync_tool_ui(self, *_):
        for act, button in self.tool_buttons.items():
            button.setChecked(act.isChecked())
        tool = ("Brush" if self.act_sel_brush.isChecked()
                else "Eraser" if self.act_sel_eraser.isChecked() else None)
        self.brush_tool_label.setText(tool or "")
        self.brush_bar.setVisible(tool is not None and self.controller.app_mode != 'connection')

    def _update_conn_count(self, *_):
        self.object_panel.conn_count.setText(f"{self._conn_total} / {self.conn_max_spinbox.value()}")

    def _change_brush_size(self, delta: int):
        old_size = self.controller.brush_size
        new_val = max(1, min(200, self.brush_size_dial.value() + delta))
        self.brush_size_dial.blockSignals(True)
        self.brush_size_dial.setValue(new_val)
        self.brush_size_dial.blockSignals(False)
        self._sync_brush_slider(new_val)
        self.controller.brush_size = new_val
        self.text(f"Brush: {new_val}px")
        self.controller._log(lambda: self._event_brush_log().key_changed(old_size, new_val))

    def _event_brush_log(self) -> BrushSizeLog:
        """Audit only: the debounced brush_size_changed emitter (built on first use)."""
        if self._event_brush_size is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(DEBOUNCE_MS)
            brush_log = BrushSizeLog(self.controller._emit, timer)
            timer.timeout.connect(lambda: self.controller._log(brush_log.flush))
            self._event_brush_size = brush_log
        return self._event_brush_size

    def toggle_mode_ui(self, mode: str):
        is_annotation = (mode == 'annotation')
        is_connection = (mode == 'connection')

        widgets_to_toggle = [
            self.commit_button,
            self.init_frame_button,
            self.forward_run_button,
            self.backward_run_button,
            self.reset_frame_button,
            self.reset_object_button,
            self.remove_object_button,
            self.add_object_button,
            self.import_mask_button,
            self.clear_all_mem_button,
            self.clear_non_perm_mem_button,
            self.object_dial,
            self.object_label_edit,
            self.object_model_edit,
            self.object_size_edit,
            self.save_soft_mask_checkbox,
            self.reference_checkbox,
            self.inverted_checkbox
        ]

        for widget in widgets_to_toggle:
            widget.setEnabled(is_annotation)

        {'annotation': self.act_annotation, 'view': self.act_view,
         'connection': self.act_connection}[mode].setChecked(True)

        # View mode (Ctrl+2) has no segment of its own and uses the Annotation layout.
        self.mode_button_group.setExclusive(False)
        self.mode_annotation_button.setChecked(is_annotation)
        self.mode_connection_button.setChecked(is_connection)
        self.mode_button_group.setExclusive(True)

        self.mode_hint.setText(self.MODE_HINTS[mode])
        self.toolbar.setVisible(not is_connection)
        self.propagate_row.setVisible(not is_connection)
        self.object_panel.set_mode(mode)
        self._sync_tool_ui()
        if not is_connection:
            self.hover_obj = None
        # Redraw so the Spotlight appears/disappears right away (set_app_mode doesn't repaint).
        if getattr(self.controller, 'vis_image', None) is not None:
            self.controller.update_canvas()

    def _on_add_connection_clicked(self):
        peer_id = self.conn_combo.currentData()
        if peer_id is not None:
            self.controller.on_add_connection(peer_id)

    def update_connections_ui(self, obj_id: int):
        labels = self.controller.object_labels
        self.conn_combo.blockSignals(True)
        self.conn_combo.clear()
        for i in range(1, self.controller.num_objects + 1):
            if i == obj_id:
                continue
            label = labels.get(i, "")
            model = self.controller.object_models.get(i, "")
            size = self.controller.object_sizes.get(i, "")
            text = f"ID: {i}"
            if label:
                text += f" | {label}"
            if model:
                text += f" | {model}"
            if size:
                text += f" | {size}"
            self.conn_combo.addItem(text, i)
        self.conn_combo.blockSignals(False)

        connections = self.controller.object_connections.get(obj_id, [])
        chips = []
        abstract_counts: dict[str, int] = {}
        for entry in connections:
            if isinstance(entry, int):
                chips.append((f"{entry} {labels.get(entry, '')}".strip(),
                              functools.partial(self.controller.on_remove_connection, entry)))
            else:
                occurrence = abstract_counts.get(entry, 0)
                abstract_counts[entry] = occurrence + 1
                chips.append((entry.capitalize(), functools.partial(
                    self.controller.on_remove_abstract_connection, entry, occurrence)))
        self._conn_total = len(connections)
        self.object_panel.set_connections(chips, "", title=f"{obj_id} · {labels.get(obj_id) or '—'}")
        self._update_conn_count()
        self.refresh_object_list()

    def update_possible_connections_ui(self, value: int, editable: bool) -> None:
        self.conn_max_spinbox.blockSignals(True)
        self.conn_max_spinbox.setValue(value)
        self.conn_max_spinbox.setEnabled(editable)
        self.conn_max_spinbox.blockSignals(False)
        self._update_conn_count()

    def image_pos_to_pixel_pos(self, x, y):
        # Convert image coordinates back to screen coordinates for drawing
        oh, ow = self.image_size.height(), self.image_size.width()
        nh, nw = self.main_canvas_size.height(), self.main_canvas_size.width()

        dominate_ratio = fit_ratio(ow, oh, nw, nh)

        # Padding
        fh, fw = nh / dominate_ratio, nw / dominate_ratio
        x += (fw - ow) / 2
        y += (fh - oh) / 2
        
        # Scale
        x *= dominate_ratio
        y *= dominate_ratio
        
        return x, y

    def on_brush_size_change(self):
        old_size = self.controller.brush_size
        self.controller.brush_size = self.brush_size_dial.value()
        self.text(f"Brush size changed to: {self.controller.brush_size}")
        self.controller._log(lambda: self._event_brush_log().dial_changed(
            old_size, self.controller.brush_size))

    def resizeEvent(self, event):
        self.controller.show_current_frame()

    def closeEvent(self, event):
        # event log session_end (no-op when the log is inactive)
        try:
            self.controller.on_app_closing('window_close')
        except Exception:
            pass
        super().closeEvent(event)

    def text(self, text):
        self.console.moveCursor(QTextCursor.MoveOperation.End)
        self.console.insertPlainText(text + '\n')

    def update_object_label(self, label_text: str):
        self.object_label_edit.blockSignals(True)
        self.object_label_edit.setText(label_text)
        self.object_label_edit.blockSignals(False)
        self.brush_obj_label.setText(label_text or '—')
        self.refresh_object_list()

    def update_object_size(self, size_text: str):
        self.object_size_edit.blockSignals(True)
        self.object_size_edit.setText(size_text)
        self.object_size_edit.blockSignals(False)

    def update_object_model(self, model_text: str):
        self.object_model_edit.blockSignals(True)
        self.object_model_edit.setText(model_text)
        self.object_model_edit.blockSignals(False)

    def update_object_reference(self, is_reference: bool):
        self.reference_checkbox.blockSignals(True)
        self.reference_checkbox.setChecked(is_reference)
        self.reference_checkbox.blockSignals(False)

    def set_inverted_flag_visible(self, visible: bool):
        # setVisible (não setEnabled): a troca de modo só mexe em setEnabled.
        self.inverted_checkbox.setVisible(visible)

    def update_object_inverted(self, is_inverted: bool):
        self.inverted_checkbox.blockSignals(True)
        self.inverted_checkbox.setChecked(is_inverted)
        self.inverted_checkbox.blockSignals(False)

    def set_canvas(self, image):
        height, width, channel = image.shape
        # if the image is RGBA, convert to RGB first by coloring the background green
        if channel == 4:
            image_rgb = image[:, :, :3].copy()
            alpha = image[:, :, 3].astype(np.float32) / 255
            green_bg = np.array([0, 255, 0])
            # soft blending
            image = (image_rgb * alpha[:, :, np.newaxis] + green_bg[np.newaxis, np.newaxis, :] *
                     (1 - alpha[:, :, np.newaxis])).astype(np.uint8)

        bytesPerLine = 3 * width

        qImg = QImage(image.data, width, height, bytesPerLine, QImage.Format.Format_RGB888)
        self.main_canvas.setPixmap(
            QPixmap(
                qImg.scaled(self.main_canvas.size(), Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.FastTransformation)))

        self.main_canvas_size = self.main_canvas.size()
        self.image_size = qImg.size()
        self._canvas_array = image  # what is on screen, at full resolution (for screenshots)

    def update_slider(self, value):
        self.lcd.blockSignals(True)
        self.lcd.setText('{: 3d} / {: 3d}'.format(value, self.controller.T - 1))
        self.lcd.blockSignals(False)
        self.tl_slider.setValue(value)

    def pixel_pos_to_image_pos(self, x, y):
        # Un-scale and un-pad the label coordinates into image coordinates
        oh, ow = self.image_size.height(), self.image_size.width()
        nh, nw = self.main_canvas_size.height(), self.main_canvas_size.width()

        dominate_ratio = fit_ratio(ow, oh, nw, nh)

        # Solve scale
        x /= dominate_ratio
        y /= dominate_ratio

        # Solve padding
        fh, fw = nh / dominate_ratio, nw / dominate_ratio
        x -= (fw - ow) / 2
        y -= (fh - oh) / 2

        return x, y

    def is_pos_out_of_bound(self, x, y):
        x, y = self.pixel_pos_to_image_pos(x, y)

        out_of_bound = ((x < 0) or (y < 0) or (x > self.w - 1) or (y > self.h - 1))

        return out_of_bound

    def get_scaled_pos(self, x, y):
        x, y = self.pixel_pos_to_image_pos(x, y)

        x = max(0, min(self.w - 1, x))
        y = max(0, min(self.h - 1, y))

        return x, y

    def forward_propagation_start(self):
        self.backward_run_button.setEnabled(False)
        self.lcd.setReadOnly(True)
        self.forward_run_button.setText(self.PAUSE_TEXT)
        self.propagate_forward_selected_button.setEnabled(False)
        self._set_propagating(True)

    def backward_propagation_start(self):
        self.forward_run_button.setEnabled(False)
        self.lcd.setReadOnly(True)
        self.backward_run_button.setText(self.PAUSE_TEXT)
        self.propagate_forward_selected_button.setEnabled(False)
        self._set_propagating(True)

    def pause_propagation(self):
        self.forward_run_button.setEnabled(True)
        self.backward_run_button.setEnabled(True)
        self.clear_all_mem_button.setEnabled(True)
        self.clear_non_perm_mem_button.setEnabled(True)
        self.lcd.setReadOnly(False)
        self.forward_run_button.setText(self.FORWARD_TEXT)
        self.backward_run_button.setText(self.BACKWARD_TEXT)
        self._set_propagating(False)
        self.tl_slider.setEnabled(True)
        self.propagate_forward_selected_button.setEnabled(True)

    def _set_propagating(self, propagating: bool):
        self._propagating = propagating
        self.progressbar.setVisible(propagating)

    def update_propagate_selected_state(self, enabled: bool):
        self.propagate_forward_selected_button.setEnabled(enabled)

    def process_events(self):
        QApplication.processEvents()

    def on_mouse_press(self, event):
        # -------------------------------------------------------------------------
        # 1. DEBUG E VERIFICAÇÕES INICIAIS
        # -------------------------------------------------------------------------
        if self.conn_combo.view().isVisible():
            return

        btn_name = "Left" if event.button() == Qt.MouseButton.LeftButton else "Right" if event.button() == Qt.MouseButton.RightButton else "Other"
        #self.text(f"--- DEBUG: Clique {btn_name} detectado em ({event.position().x():.1f}, {event.position().y():.1f}) ---")

        if self.is_pos_out_of_bound(event.position().x(), event.position().y()):
            #self.text("DEBUG: Clique ignorado (Fora dos limites da imagem).")
            self.controller._log(lambda: self.controller._click_ignored(
                'out_of_bounds', *self.pixel_pos_to_image_pos(event.position().x(),
                                                              event.position().y())))
            return

        # -------------------------------------------------------------------------
        # 2. CÁLCULO DE COORDENADAS (Unificado)
        # -------------------------------------------------------------------------
        # Calculamos aqui para usar em todos os blocos abaixo
        ex, ey = self.get_scaled_pos(event.position().x(), event.position().y())
        #self.text(f"DEBUG: Posição escalada na imagem: x={ex:.1f}, y={ey:.1f}")

        modifiers = QApplication.keyboardModifiers()

        tool = self.controller.selection_tool
        if tool in ['brush', 'eraser'] and self.controller.app_mode == 'annotation':
            self.controller.is_drawing = True
            is_eraser = (tool == 'eraser')
            if event.button() == Qt.MouseButton.RightButton:
                is_eraser = not is_eraser
            # Guarda o estado da borracha para o on_mouse_motion não precisar recalcular
            self._current_stroke_is_eraser = is_eraser
            self.controller.apply_brush(ex, ey, is_eraser)
            return
        # -------------------------------------------------------------------------
        # 3. LÓGICA YOLO (Prioridade Alta - Overlay)
        # -------------------------------------------------------------------------
        # Verifica se clicou numa sugestão amarela
        if self.controller.show_yolo_suggestions:
             box_idx = self.controller.get_box_index_at(ex, ey)
             
             if box_idx != -1:
                 self.text(f"DEBUG: Click INTERCEPTED by YOLO box (Index: {box_idx})")

                 # Clique Direito: Modo de Edição (Mover/Esticar)
                 if event.button() == Qt.MouseButton.RightButton:
                     self.text("DEBUG: YOLO action: Edit (convert to RubberBand)")
                     rect = self.controller.get_yolo_box_rect(box_idx)
                     
                     # Converter coords da imagem -> tela para desenhar o rubberband visualmente
                     x1, y1 = self.image_pos_to_pixel_pos(rect[0], rect[1])
                     x2, y2 = self.image_pos_to_pixel_pos(rect[2], rect[3])
                     
                     self.origin_mouse_pos = QPoint(int(x1), int(y1))
                     self.rubber_band.setGeometry(QRect(QPoint(int(x1), int(y1)), QPoint(int(x2), int(y2))).normalized())
                     self.rubber_band.show()
                     
                     # Troca para ferramenta bbox para permitir o "release" do mouse terminar o desenho
                     self.controller.selection_tool = 'bbox' 
                     self.controller._log(self.controller._yolo_edit_started)
                     self.controller.remove_yolo_candidate(box_idx)
                     return # Encerra aqui

                 # Clique Esquerdo: Aceitar
                 elif event.button() == Qt.MouseButton.LeftButton:
                     self.text("DEBUG: YOLO action: Accept candidate")
                     self.controller.accept_yolo_candidate(box_idx)
                     return # Encerra aqui

        # -------------------------------------------------------------------------
        # 4. LÓGICA BBOX MANUAL (Ferramenta Selecionada)
        # -------------------------------------------------------------------------
        # Só entra aqui se NÃO clicou numa caixa YOLO (devido aos returns acima)
        # E se não estiver segurando CTRL (pois CTRL força o modo 'Pick')
        if (self.controller.selection_tool == 'bbox' and 
            self.controller.app_mode == 'annotation' and 
            event.button() == Qt.MouseButton.LeftButton and
            modifiers != Qt.KeyboardModifier.ControlModifier):
            
            self.text("DEBUG: Starting Manual BBox (RubberBand)")
            self.origin_mouse_pos = event.position().toPoint()
            self.rubber_band.setGeometry(QRect(self.origin_mouse_pos, QSize()))
            self.rubber_band.show()
            return # Encerra aqui para não gerar clique pontual

        # -------------------------------------------------------------------------
        # 5. LÓGICA PADRÃO (Clique Pontual / Pick / Interação)
        # -------------------------------------------------------------------------
        action = None

        # Shift + Clique Direito = Track Negative (Âncora de Fundo)
        if (modifiers == Qt.KeyboardModifier.ShiftModifier and event.button() == Qt.MouseButton.RightButton):
            action = 'track_negative'
            self.text("DEBUG: Action set: TRACK NEGATIVE (Background Anchor)")

        # Ctrl + Clique Esquerdo = Pick (Selecionar objeto clicado)
        elif (modifiers == Qt.KeyboardModifier.ControlModifier and 
            event.button() == Qt.MouseButton.LeftButton):
            action = 'pick'
            self.text("DEBUG: Action set: PICK")
        
        # Botão Esquerdo = Clique Positivo (Add)
        elif event.button() == Qt.MouseButton.LeftButton:
            action = 'left'
            self.text("DEBUG: Action set: LEFT (Add)")
        
        # Botão Direito = Clique Negativo (Remove)
        elif event.button() == Qt.MouseButton.RightButton:
            action = 'right'
            self.text("DEBUG: Action set: RIGHT (Remove)")
        
        # Botão do Meio = Trocar visualização overlay
        elif event.button() == Qt.MouseButton.MiddleButton:
            action = 'middle'
            self.text("DEBUG: Action set: MIDDLE (Vis)")

        if action is None:
            self.text("DEBUG: No action mapped, ignoring.")
            return

        # Executa a ação final
        self.text(f"DEBUG: Sending click to controller (Action: {action})")
        self.click_fn(action, ex, ey)

    def on_mouse_motion(self, event):
        pos = self.cursor_pos = event.position()
        mode = self.controller.app_mode
        if mode == 'connection' and self.controller.curr_mask is not None:
            if self.is_pos_out_of_bound(pos.x(), pos.y()):
                self._set_hover(None)
            else:
                hx, hy = self.get_scaled_pos(pos.x(), pos.y())
                self._set_hover(int(self.controller.curr_mask[int(hy), int(hx)]) or None)
            self.main_canvas.update()
        elif mode == 'annotation' and self.controller.selection_tool in ('brush', 'eraser'):
            self.main_canvas.update()

        if not self.rubber_band.isHidden():
            self.rubber_band.setGeometry(QRect(self.origin_mouse_pos, event.position().toPoint()).normalized())
            return

        ex, ey = self.get_scaled_pos(event.position().x(), event.position().y())
        
        tool = self.controller.selection_tool
        if tool in ['brush', 'eraser'] and getattr(self.controller, 'is_drawing', False):
            # Usa o flag salvo no press — evita recalcular modifier + botão a cada pixel
            is_eraser = getattr(self, '_current_stroke_is_eraser', tool == 'eraser')
            self.controller.apply_brush(ex, ey, is_eraser)
            return

        # Se estiver em modo de visualização, mostra tooltip
        if self.controller.app_mode == 'view':
            info_text = self.controller.get_object_info_at(ex, ey)
            if info_text:
                # Mostra o tooltip perto do mouse, mas sem piscar demais
                # O QToolTip padrão do Qt lida bem com chamadas repetidas se o texto for o mesmo
                QToolTip.showText(event.globalPosition().toPoint(), info_text, self.main_canvas)
            else:
                QToolTip.hideText()
        else:
            # Comportamento original (arrastar cliques, etc)
            self.on_mouse_motion_xy(ex, ey)

    def on_mouse_release(self, event):
        if getattr(self.controller, 'is_drawing', False):
            self.controller.is_drawing = False
            # Uma única sincronização GPU ao terminar o traço
            self.controller.finish_brush_stroke()
            self.text("Stroke finished and saved.")
            return

        # Finaliza o desenho da BBox
        if not self.rubber_band.isHidden():
            self.rubber_band.hide()
            
            # Pega o retângulo desenhado em coordenadas do widget (pixel da tela)
            rect_widget = self.rubber_band.geometry()
            
            # Precisamos converter o TopLeft e o BottomRight para coordenadas da imagem real
            x1, y1 = self.get_scaled_pos(rect_widget.left(), rect_widget.top())
            x2, y2 = self.get_scaled_pos(rect_widget.right(), rect_widget.bottom())
            
            # Chama o controlador para processar a caixa
            self.controller.on_bbox_complete(x1, y1, x2, y2)

    def on_play_video(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText('▶')
            self.controller._log(lambda: self.controller._emit(Playback(state='stop')))
        else:
            self.timer.start(1000 // 30)
            self.play_button.setText('■')
            self.controller._log(lambda: self.controller._emit(Playback(state='start')))

    def open_file(self, prompt):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self,
                                                   prompt,
                                                   "",
                                                   "Image files (*)",
                                                   options=options)
        return file_name

    def set_object_color(self, object_id: int):
        r, g, b = davis_palette_np[object_id]
        rgb = f'rgb({r},{g},{b})'
        self.object_color.setStyleSheet('QLabel {background: ' + rgb + ';}')
        self.object_color.setText(f'{object_id}')
        swatch = 'QLabel {background: ' + rgb + '; border-radius: 3px;}'
        self.active_swatch.setStyleSheet(swatch)
        self.brush_obj_swatch.setStyleSheet(swatch)
        self.active_title.setText(f'Object {object_id}')
        self.propagate_forward_selected_button.setIcon(swatch_icon((r, g, b)))
        self.refresh_object_list()

    def progressbar_update(self, progress: float):
        self.progressbar.setValue(int(progress * 100))
        self.progressbar.setVisible(progressbar_visible(progress, self._propagating))
        self.process_events()

    def open_scale_dialog(self, current_value: float = None) -> float:
        dialog = QDialog(self)
        dialog.setWindowTitle("Configure Workspace Scale")

        layout = QVBoxLayout(dialog)

        label = QLabel("This workspace's scale has not been set yet.\n"
                       "Enter the scale factor in millimeters.")
        layout.addWidget(label)

        form = QFormLayout()
        scale_input = QLineEdit()
        scale_input.setPlaceholderText("0.00")

        validator = QRegularExpressionValidator(QRegularExpression(r"\d+\.\d{1,2}"))
        scale_input.setValidator(validator)

        display_value = f"{current_value:.2f}" if current_value is not None else "1.00"
        scale_input.setText(display_value)

        form.addRow("Scale (mm):", scale_input)
        layout.addLayout(form)

        error_label = QLabel("")
        error_label.setStyleSheet("color: red;")
        layout.addWidget(error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(buttons)

        buttons.rejected.connect(dialog.reject)

        def on_save():
            text = scale_input.text().strip()
            try:
                value = float(text)
            except ValueError:
                error_label.setText("Invalid format. Use the format: 123.45")
                return
            if value <= 0:
                error_label.setText("The scale must be greater than zero.")
                return
            dialog.done(1)

        buttons.accepted.connect(on_save)

        result = dialog.exec()
        if result == 1:
            return float(scale_input.text().strip())
        return None
