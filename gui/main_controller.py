import os
from os import path
import logging
from typing import Literal, Dict, Optional
import json
import cv2
# fix conflicts between qt5 and cv2
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH")

import torch
try:
    from torch import mps
except:
    print('torch.MPS not available.')
from torch import autocast
from torchvision.transforms.functional import to_tensor
import numpy as np
from omegaconf import DictConfig, open_dict

from cutie.model.cutie import CUTIE
from cutie.inference.inference_core import InferenceCore

from gui.interaction import *
from gui.interactive_utils import *
from gui.resource_manager import ResourceManager
from gui.gui import GUI
from gui.click_controller import ClickController
from gui.reader import PropagationReader, get_data_loader
from gui.exporter import convert_frames_to_video, convert_mask_to_binary
from gui.sam_click_controller import SAMClickController, SamServerError
from gui.sam_propagator import SamPropagator
from gui.sam_server_manager import (MODELS as SAM_MODELS, SamServerManager, SamServerSettings,
                                    expected_name)

from cutie.utils.download_models import download_models_if_needed


import shutil
import sys
import copy
import platform
import time
from PySide6.QtWidgets import QMessageBox
from PySide6.QtCore import QTimer

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from gui.event_log import measure
from gui.event_log.bus import EventBus
from gui.event_log.events import (Event, SessionStart, SessionEnd, ModelActivated, AppFocus,
                                  MaskFirstSeen, Click, ClickSessionStart, ClickSessionEnd,
                                  ClickIgnored, BboxDrawn, AutoNegativeAnchors, BrushStroke,
                                  ToolChanged, ModeChanged, ObjectSelected, ObjectAdded,
                                  FrameCleared, ObjectFrameCleared, ObjectRemoved, Undo,
                                  PolylineVertexAdded, PolylineCleared, PolylineApplied,
                                  ExclusionPolygonApplied, MaskImported, LayerImported,
                                  ObjectAttributeChanged, PropagationStarted, ReferenceCommitted,
                                  PropagationFrame, PropagationEnded, PropagationPauseRequested,
                                  MemoryCleared, MemoryParamsChanged, FrameChanged, VisChanged,
                                  SettingsChanged, Export, DeprecatedFeatureUsed)
from gui.event_log.brush_size import BrushSizeLog
from gui.event_log.stroke import StrokeAccumulator
from gui.event_log.models import ModelDescriptor, describe_cutie
from gui.event_log.session import (should_activate, new_session_id, git_info, continuity_from,
                                   max_mask_minus_log_s, count_mask_pngs, EVENTS_FILE,
                                   PROVENANCE_FILE)
from gui.event_log.listeners.jsonl_recorder import JsonlRecorder
from gui.event_log.listeners.provenance import ProvenanceTracker

log = logging.getLogger()


def _store_tokens(store) -> tuple:
    """(perm, non_perm) tokens of bucket 0, as the gauges read them.

    ``perm_end_pt`` is a defaultdict in Cutie: checked first so the read never inserts a key.
    """
    perm = int(store.perm_size(0)) if 0 in store.perm_end_pt else 0
    return perm, int(store.size(0)) - perm


def _overwrote(info: dict) -> bool:
    """A propagated frame changed the object's mask (no IoU: only if it erased it)."""
    if info['iou'] is None:
        return bool(info['area_before']) and info['area_after'] == 0
    return info['iou'] < 1


def _propagation_end_reason(pause_requested: bool, exit_reason: str) -> str:
    """A pause press wins over whichever break (or loader end) closed the loop."""
    return 'user_paused' if pause_requested else exit_reason


SAM_START_TIMEOUT_S = 300


class MainController():

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        self.initialized = False

        # always created, inactive until _init_event_log() starts it
        self.bus = EventBus()
        self.provenance: Optional[ProvenanceTracker] = None
        self._recorder: Optional[JsonlRecorder] = None
        self._model_ids: Dict[str, str] = {}
        self._event_click_session: Optional[dict] = None  # {obj, frame, n_clicks}; log only
        self._event_click_via = 'direct'  # 'bbox_center'/'yolo' while on_bbox_complete clicks; log only
        self._event_yolo_edit_pending = False  # next bbox completes a YOLO box edit; log only
        self._event_frame_origin: Optional[str] = None  # set around tl_slider.setValue; log only
        self._event_frame_from: Optional[int] = None  # playback moves curr_ti first; log only
        self._event_stroke: Optional[StrokeAccumulator] = None  # open brush stroke; log only
        self._event_removed_at: Optional[float] = None  # monotonic time of last removal; log only
        self._event_run: Optional[dict] = None  # current propagation run; log only
        self._event_run_n = 0  # propagation runs started this session; log only
        self._event_trigger: Optional[str] = None  # handler that started the next run; log only
        self._event_pause_requested = False  # pause pressed during the current run; log only
        self._event_memory_params: Optional[dict] = None  # last logged memory params; log only

        # setting up the workspace
        if cfg["workspace"] is None:
            if cfg["images"] is not None:
                basename = path.basename(cfg["images"])
            elif cfg["video"] is not None:
                basename = path.basename(cfg["video"])[:-4]
            else:
                raise NotImplementedError('Either images, video, or workspace has to be specified')

            cfg["workspace"] = path.join(cfg['workspace_root'], basename)

        # reading arguments
        self.cfg = cfg
        self.num_objects = cfg['num_objects']
        self.device = cfg['device']
        self.amp = cfg['amp']

        # initializing the network(s)
        self.object_labels: Dict[int, str] = {}
        self.labels_file_path = path.join(self.cfg['workspace'], 'object_labels.json')
        self.load_labels()

        self.object_models: Dict[int, str] = {}
        self.models_file_path = path.join(self.cfg['workspace'], 'models.json')
        self.load_models()

        self.object_sizes: Dict[int, str] = {}
        self.sizes_file_path = path.join(self.cfg['workspace'], 'sizes.json')
        self.load_sizes()

        self.object_references: Dict[int, bool] = {}
        self.references_file_path = path.join(self.cfg['workspace'], 'references.json')
        self.load_references()

        # workspace_config precisa vir antes do inverted.json: use_inverted_flag decide se ele é lido.
        self.workspace_config_path = path.join(self.cfg['workspace'], 'workspace_config.json')
        self.scale_factor: Optional[float] = None
        self.use_inverted_flag: bool = True
        self.load_workspace_config()

        self.object_inverted: Dict[int, bool] = {}
        self.inverted_file_path = path.join(self.cfg['workspace'], 'inverted.json')
        self.load_inverted()

        self.object_connections: Dict[int, list] = {}
        self.connections_file_path = path.join(self.cfg['workspace'], 'connections.json')
        self.load_connections()

        self.object_possible_connections: Dict[int, int] = {}
        self.possible_connections_file_path = path.join(self.cfg['workspace'], 'possible_connections.json')
        self.load_possible_connections()

        self.polylines_file_path = path.join(self.cfg['workspace'], 'polylines.json')
        self.load_polylines()

        # Cliques (positivos/negativos) que geraram cada máscara, por objeto/frame.
        self.object_clicks: Dict[int, Dict[int, dict]] = {}
        self.clicks_file_path = path.join(self.cfg['workspace'], 'clicks.json')
        self.load_clicks()

        # Update num_objects from loaded labels if higher
        cfg['num_objects'] = max(cfg['num_objects'], max(self.object_labels.keys()) if self.object_labels else 0)
        self.initialize_networks()

        # main components
        self.res_man = ResourceManager(cfg)
        if 'workspace_init_only' in cfg and cfg['workspace_init_only']:
            return
        self.processor = InferenceCore(self.cutie, self.cfg)
        self.num_objects = cfg['num_objects'] # Re-set num_objects after potential update
        self.gui = GUI(self, self.cfg)
        self.gui.set_inverted_flag_visible(self.use_inverted_flag)

        # initialize control info
        self.length: int = self.res_man.length
        self.interaction: Interaction = None
        self.interaction_type: str = 'Click'
        self.app_mode: str = 'annotation'
        self.selection_tool: str = 'click'
        self.brush_size: int = 10
        self.last_deleted_info: Dict = None
        self.curr_ti: int = 0
        self.curr_object: int = 1
        self.single_object_propagation: Optional[int] = None
        self.propagating: bool = False
        self.propagate_direction: Literal['forward', 'backward', 'none'] = 'none'
        self.last_ex = self.last_ey = 0

        # current frame info
        self.curr_frame_dirty: bool = False
        self.curr_image_np: np.ndarray = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.curr_image_torch: torch.Tensor = None
        self.curr_mask: np.ndarray = np.zeros((self.h, self.w), dtype=np.uint8)
        self.curr_prob: torch.Tensor = torch.zeros((self.num_objects + 1, self.h, self.w),
                                                   dtype=torch.float).to(self.device)
        self.curr_prob[0] = 1

        # visualization info
        self.vis_mode: str = 'davis'
        self.vis_image: np.ndarray = None
        self.save_visualization_mode: str = 'None'
        self.save_soft_mask: bool = False

        self.interacted_prob: torch.Tensor = None
        self.overlay_layer: np.ndarray = None
        self.overlay_layer_torch: torch.Tensor = None

        # the object id used for popup/layer overlay
        self.vis_target_objects = list(range(1, self.num_objects + 1))

        self.load_current_image_mask()
        self.show_current_frame()

        # initialize stuff
        self.update_memory_gauges()
        self.update_gpu_gauges()
        self.gui.work_mem_min.setValue(self.processor.memory.min_mem_frames)
        self.gui.work_mem_max.setValue(self.processor.memory.max_mem_frames)
        self.gui.long_mem_max.setValue(self.processor.memory.max_long_tokens)
        self.gui.mem_every_box.setValue(self.processor.mem_every)

        # for exporting videos
        self.output_fps = cfg['output_fps']
        self.output_bitrate = cfg['output_bitrate']

        # set callbacks
        self.gui.on_mouse_motion_xy = self.on_mouse_motion_xy
        self.gui.click_fn = self.click_fn

        self.show_yolo_suggestions = True
        self.yolo_data = {} # Dict[int, List[Dict]] -> {frame_idx: [detections]}

        self.active_model_name = 'RITM'

        # Dict[obj_id, List[Tuple[frame_idx, x, y]]]
        # Cada objeto possui sua própria cerca de contenção independente.
        self.negative_anchors: Dict[int, list] = {}

        self.gui.showMaximized()
        self.gui.text('Initialized.')
        self.initialized = True

        if self.scale_factor is None:
            QTimer.singleShot(0, self.on_configure_scale)

        # try to load the default overlay
        self._try_load_layer('./docs/uiuc.png')
        self.gui.set_object_color(self.curr_object)
        self.update_config()
        self.gui.update_object_label(self.object_labels.get(self.curr_object, ""))
        self.gui.update_object_model(self.object_models.get(self.curr_object, ""))
        self.gui.update_object_size(self.object_sizes.get(self.curr_object, ""))
        self.gui.update_object_reference(self.object_references.get(self.curr_object, False))
        self.gui.update_object_inverted(self.object_inverted.get(self.curr_object, False))

        self._init_event_log()

    # ------------------------------------------------------------------ event log
    def _log(self, fn) -> None:
        """Run the audit emission ``fn`` (a no-arg callable) safely.

        Every emission site in controller/GUI code goes through this helper: it returns at once
        when the event log is inactive (so no measurement is ever computed), and otherwise calls
        ``fn()`` inside ``try/except Exception``, routing any error to ``bus.report_error``
        (stderr + one ``gui.text``). It never raises into the GUI and ``fn`` must only read
        controller state.
        """
        if not self.bus.active:
            return
        try:
            fn()
        except Exception as e:
            self.bus.report_error(f'event log emission failed: {e!r}')

    def _emit(self, event: Event) -> None:
        self.bus.emit(event)

    def _log_capture(self, fn):
        """Like ``_log`` but returns ``fn()``; None when inactive (fn not called) or on error."""
        if not self.bus.active:
            return None
        try:
            return fn()
        except Exception as e:
            self.bus.report_error(f'event log capture failed: {e!r}')
            return None

    # ---- clicks (call via _log / _log_capture) ----
    def _click_ignored(self, reason: str, x, y) -> None:
        self._emit(ClickIgnored(reason=reason, x=float(x), y=float(y)))

    def _start_click_session(self, obj: int, frame: int) -> None:
        self._end_click_session('other')  # defensive: an end the log did not see
        self._event_click_session = {'obj': int(obj), 'frame': int(frame), 'n_clicks': 0}
        self._emit(ClickSessionStart(obj=int(obj), frame=int(frame)))

    def _end_click_session(self, cause: str) -> None:
        session = self._event_click_session
        if session is None:
            return
        self._event_click_session = None
        self._emit(ClickSessionEnd(cause=cause, **session))

    def _curr_object_snapshot(self) -> dict:
        obj, frame = int(self.curr_object), int(self.curr_ti)
        return {'obj': obj, 'frame': frame,
                'area_before': int(np.count_nonzero(self.curr_mask == obj))}

    def _click_after_model(self, obj: int) -> dict:
        """Measures on the clicker output before the polyline barrier (reads only)."""
        # same reduction as torch_prob_to_numpy_mask (argmax indices -> uint8), counted on the GPU
        indices = torch.max(self.interacted_prob, dim=0).indices.to(torch.uint8)
        area = int((indices == obj).sum().item())
        try:
            it = self.interaction
            suppressed = measure.suppressed_other_px(it.obj_mask, it.prev_mask, it.tar_obj)
        except Exception:
            suppressed = None
        return {'area_after_model': area, 'suppressed_other_px': suppressed}

    def _emit_click(self, before: Optional[dict], after_model: Optional[dict], x, y,
                    positive: bool, latency_ms: float, new_session: bool) -> None:
        if before is None:
            return
        obj, frame = before['obj'], before['frame']
        session = self._event_click_session
        if session is None or (session['obj'], session['frame']) != (obj, frame):
            self._start_click_session(obj, frame)
            session = self._event_click_session
        idx = session['n_clicks']
        session['n_clicks'] += 1
        area_before = before['area_before']
        kind = self.provenance.classify_click(frame, obj, had_mask=area_before > 0)
        after_model = after_model or {'area_after_model': None, 'suppressed_other_px': None}
        self._emit(Click(
            obj=obj, frame=frame, x=float(x), y=float(y), positive=bool(positive),
            session_click_idx=idx, kind=kind, latency_ms=float(latency_ms),
            area_before=area_before, area_after_model=after_model['area_after_model'],
            area_after_barrier=int(np.count_nonzero(self.curr_mask == obj)),
            suppressed_other_px=after_model['suppressed_other_px'], via=self._event_click_via))
        if new_session:
            count = sum(1 for (t, _, _) in self.negative_anchors.get(obj, []) if t == frame)
            if count:
                self._emit(AutoNegativeAnchors(obj=obj, frame=frame, count=count))

    # ---- brush strokes (call via _log / _log_capture) ----
    def _open_brush_stroke(self, x, y, is_eraser: bool) -> StrokeAccumulator:
        stroke = StrokeAccumulator(
            obj=self.curr_object, frame=self.curr_ti, tool=self.selection_tool,
            effective_erase=is_eraser, radius=self.brush_size,
            mask_before=self.curr_mask.copy(), t0=time.monotonic())
        stroke.add(x, y)
        return stroke

    def _close_brush_stroke(self, closed_by: str) -> None:
        stroke = self._event_stroke
        if stroke is None:
            return
        self._event_stroke = None
        self._emit(BrushStroke(closed_by=closed_by,
                               **stroke.finish(self.curr_mask, time.monotonic())))

    # ---- navigation, settings, deprecated features (call via _log / _log_capture) ----
    def _frame_changed(self, target_ti: int) -> None:
        """Before on_slider_update touches curr_ti; nothing when the frame does not change."""
        from_frame = self._event_frame_from if self._event_frame_from is not None else self.curr_ti
        if int(from_frame) == int(target_ti):
            return
        self._emit(FrameChanged(from_frame=int(from_frame), to_frame=int(target_ti),
                                left_dirty=bool(self.curr_frame_dirty),
                                origin=self._event_frame_origin or 'slider'))
        self._checkpoint_provenance()

    def _checkpoint_provenance(self) -> None:
        self.provenance.save()  # writes only when dirty

    def _set_frame_via(self, origin: str, value: int, from_frame: Optional[int] = None) -> None:
        """tl_slider.setValue(value) with the frame_changed origin set around it."""
        self._event_frame_origin, self._event_frame_from = origin, from_frame
        try:
            self.gui.tl_slider.setValue(value)
        finally:
            self._event_frame_origin = self._event_frame_from = None

    def _setting_changed(self, field: str, old, new, cls=SettingsChanged) -> None:
        if old != new:
            self._emit(cls(field=field, old=old, new=new))

    def _deprecated(self, feature: str, action: str, frame=None, obj=None,
                    source: str = 'user') -> None:
        self._emit(DeprecatedFeatureUsed(
            feature=feature, action=action, frame=int(frame) if frame is not None else None,
            obj=int(obj) if obj is not None else None, source=source))

    def _yolo_edit_started(self) -> None:
        """GUI right-clicked a YOLO box: the next on_bbox_complete is that edit (via='yolo')."""
        self._event_yolo_edit_pending = True
        self._deprecated('yolo', 'edit', self.curr_ti, self.curr_object)

    def _flush_brush_size(self) -> None:
        brush_log = getattr(self.gui, '_event_brush_size', None)
        if isinstance(brush_log, BrushSizeLog):
            brush_log.flush()

    # ---- clears, removal, undo, polylines, imports, attributes (call via _log / _log_capture) ----
    def _clear_before(self) -> dict:
        frame = int(self.curr_ti)
        clicks = {}
        for obj, frames in self.object_clicks.items():
            entry = frames.get(frame)
            if entry is not None:
                clicks[int(obj)] = {'pos': len(entry.get('pos') or []),
                                    'neg': len(entry.get('neg') or [])}
        return {'frame': frame, 'px_by_obj': measure.areas(self.curr_mask),
                'clicks_by_obj': clicks}

    def _removal_before(self, obj: int) -> dict:
        prev = self.last_deleted_info
        return {'px_by_frame': {}, 'clicks_snapshot': copy.deepcopy(self.object_clicks.get(obj)),
                'undo_backup_discarded': int(prev['id']) if prev is not None else None}

    def _object_removal_cancelled(self, obj: int, where: str) -> None:
        self._emit(ObjectRemoved(obj=int(obj), frames=[], px_by_frame={}, clicks_snapshot=None,
                                 cancelled_at=where, undo_backup_discarded=None))

    def _object_removed(self, obj: int, frames: list, before: Optional[dict],
                        failed: bool = False) -> None:
        """``failed``: removal raised; ``frames`` are those already written without obj."""
        if before is None:
            return
        self._event_removed_at = time.monotonic()
        frames = [int(f) for f in frames]
        if failed:
            before = dict(before, px_by_frame={f: px for f, px in before['px_by_frame'].items()
                                               if f in frames})
        self._emit(ObjectRemoved(obj=int(obj), frames=frames, cancelled_at=None, failed=failed,
                                 **before))

    def _undo_logged(self, result: str, info: Optional[dict],
                     n_restored: Optional[int] = None) -> None:
        """``n_restored``: frames restored before a failure (result 'failed')."""
        removed_at = self._event_removed_at
        if result == 'restored':
            self._event_removed_at = None
        if n_restored is None:
            n_restored = len(info['frames_affected']) if info else 0
        self._emit(Undo(
            result=result, obj=int(info['id']) if info else None,
            n_frames=int(n_restored),
            seconds_since_remove=(time.monotonic() - removed_at
                                  if info and removed_at is not None else None)))

    def _emit_mask_edit(self, cls, obj: int, before, **fields) -> None:
        if before is None:
            return
        self._emit(cls(obj=int(obj), frame=int(self.curr_ti), **fields,
                       **measure.edit_diff(before, self.curr_mask, int(obj))))

    def _layer_imported(self, file_name, prev: Optional[list]) -> None:
        if prev is not None and self.overlay_layer is not prev[0]:
            self._emit(LayerImported(file=str(file_name)))

    def _attribute_before(self, attrs: dict) -> tuple:
        return (attrs.get(self.curr_object),)

    def _attribute_changed(self, field: str, attrs: dict, before: Optional[tuple]) -> None:
        """Stored value before/after the handler (None = not set); emit only on change."""
        if before is None:
            return
        old, new = before[0], attrs.get(self.curr_object)
        if old != new:
            self._emit(ObjectAttributeChanged(obj=int(self.curr_object), field=field,
                                              old=old, new=new))

    # ---- propagation and memory (call via _log / _log_capture) ----
    def _propagation_pause_requested(self, key: str) -> None:
        run = self._event_run
        self._event_pause_requested = True
        self._emit(PropagationPauseRequested(run_id=run['run_id'] if run else None, key=key))

    def _tokens_or_none(self, store: str) -> Optional[tuple]:
        """``_store_tokens`` of ``processor.memory.<store>``; None when it cannot be read."""
        try:
            return _store_tokens(getattr(self.processor.memory, store))
        except Exception:
            return None

    def _perm_tokens(self) -> Optional[int]:
        work = self._tokens_or_none('work_mem')
        return work[0] if work is not None else None

    def _memory_tokens(self) -> dict:
        work = self._tokens_or_none('work_mem')
        long = self._tokens_or_none('long_mem')
        return {'perm': work[0] if work is not None else None,
                'work': work[1] if work is not None else None,
                'long': long[1] if long is not None else None}

    def _propagation_flags(self) -> dict:
        """Same conditions as on_propagate's sensory clear and InferenceCore recreation."""
        return {'sensory_cleared': bool(self.curr_ti == 0),
                'processor_recreated': bool(self.active_propagator == 'Cutie' and
                                            self._last_propagation_num_objects != self.num_objects)}

    def _propagation_started(self, flags: dict) -> None:
        self._event_run = None  # a failure below must not leave the previous run's id
        self._event_run_n += 1
        single = self.single_object_propagation
        active = [int(o) for o in self.active_prop_objects.tolist() if int(o) != 0]
        run = {'run_id': f'{self.bus.session_id[:8]}-{self._event_run_n}',
               't0': time.perf_counter(), 'active': active,
               'objects': [int(single)] if single is not None else active,
               'perm_before': self._perm_tokens()}
        trigger = self._event_trigger or 'other'
        self._event_trigger = None
        self._event_pause_requested = False
        self._event_run = run
        self._emit(PropagationStarted(
            run_id=run['run_id'], start_frame=int(self.curr_ti),
            direction=str(self.propagate_direction), mode='single' if single is not None else 'all',
            single_obj=int(single) if single is not None else None, active_objects=active,
            polyline_objects=sorted(int(o) for o, v in self.negative_anchors.items() if v),
            trigger=trigger, **flags))

    def _reference_committed(self, perm_before: Optional[int], objects: list,
                             implicit: bool) -> None:
        self._emit(ReferenceCommitted(
            frame=int(self.curr_ti), objects=[int(o) for o in objects],
            perm_tokens_before=perm_before, perm_tokens_after=self._perm_tokens(),
            implicit=implicit, source='auto' if implicit else 'user'))

    def _propagation_frame_record(self, idx: int, before, preserved_px: int, conflict_px: int,
                                  t0: Optional[float]) -> None:
        """One propagated frame: ``before`` is the mask the loop loaded from disk (or None)."""
        run = self._event_run
        frame = int(self.curr_ti)
        changes = measure.object_changes(before, self.curr_mask, run['objects'])
        overwrote = [o for o, info in changes.items()
                     if _overwrote(info) and self.provenance.is_manually_edited(frame, o)]
        self._emit(PropagationFrame(
            run_id=run['run_id'], frame=frame, idx=int(idx),
            objects={str(o): info for o, info in changes.items()},
            preserved_px=int(preserved_px), conflict_px=int(conflict_px),
            overwrote_corrected=overwrote,
            ms=round((time.perf_counter() - t0) * 1000, 3) if t0 is not None else None))

    def _propagation_ended(self, n_frames: int, exit_reason: str) -> None:
        run = self._event_run or {}
        t0 = run.get('t0')
        reason = _propagation_end_reason(self._event_pause_requested, exit_reason)
        self._event_run = None
        self._event_pause_requested = False
        self._emit(PropagationEnded(
            run_id=run.get('run_id'), end_frame=int(self.curr_ti), n_frames=int(n_frames),
            duration_s=round(time.perf_counter() - t0, 3) if t0 is not None else None,
            reason=reason))
        self._checkpoint_provenance()

    def _memory_params(self) -> dict:
        lt = self.cfg['long_term']
        raw = {'min_mem_frames': lt['min_mem_frames'], 'max_mem_frames': lt['max_mem_frames'],
               'max_num_tokens': lt['max_num_tokens'], 'mem_every': self.cfg['mem_every']}
        return {k: int(v) if v is not None else None for k, v in raw.items()}

    def _memory_params_changed(self) -> None:
        params = self._memory_params()
        if params != self._event_memory_params:
            self._event_memory_params = params
            self._emit(MemoryParamsChanged(params=params))

    def _init_event_log(self) -> None:
        """Activate the event log if allowed; otherwise leave the workspace untouched."""
        try:
            if not self.cfg.get('event_log', True):
                return
            workspace = self.cfg['workspace']
            active, activation = should_activate(workspace)
            if not active:
                if activation == 'existing_data':
                    self.gui.text('Event log inactive: workspace already has data without events.jsonl.')
                else:
                    print(f'Event log inactive: {activation}', file=sys.stderr)
                return
            # everything below up to bus.start() only reads; nothing is written yet
            events_path = path.join(workspace, EVENTS_FILE)
            provenance_path = path.join(workspace, PROVENANCE_FILE)
            mask_dir = self.res_man.mask_dir
            mask_offset = max_mask_minus_log_s(events_path, mask_dir)
            continuity = continuity_from(path.isfile(events_path), mask_offset)
            if activation == 'continued':
                with open(events_path, encoding='utf-8', errors='replace') as fh:
                    provenance = ProvenanceTracker.from_events(fh, path=provenance_path)
            else:
                provenance = ProvenanceTracker(provenance_path)
            descriptors = [describe_cutie(self.cfg, str(self.device)), self.click_ctrl.describe()]
            start = SessionStart(
                workspace=path.abspath(workspace), activation=activation, continuity=continuity,
                git=git_info(path.dirname(path.dirname(path.abspath(__file__)))),
                env=self._env_info(), n_frames=int(self.length), height=int(self.h),
                width=int(self.w), n_objects=int(self.num_objects),
                n_masks_existing=count_mask_pngs(mask_dir),
                n_click_frames_existing=sum(len(f) for f in self.object_clicks.values()),
                scale_factor=self.scale_factor, max_mask_minus_log_s=mask_offset)
        except Exception as e:
            self.bus.stop()
            print(f'event log disabled: {e!r}', file=sys.stderr)
            return

        self.provenance = provenance
        self._recorder = JsonlRecorder(events_path)
        self.bus.on_error = self.gui.text
        self.bus.subscribe(self._recorder)
        self.bus.subscribe(self.provenance)
        self.bus.start(new_session_id())
        for d in descriptors:
            self.bus.set_model(d.role, d.id)
            self._model_ids[d.role] = d.id
        self._emit(start)
        for d in descriptors:
            self._emit(ModelActivated(role=d.role, descriptor=d.to_dict(), cause='startup'))
        self._log(lambda: self._mask_first_seen(self.curr_ti, self.curr_mask))
        self._log(self.provenance.save)  # continued workspace: persist the replayed state now
        self._event_memory_params = self._log_capture(self._memory_params)
        self._log(self._connect_app_signals)

    def _connect_app_signals(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        app.aboutToQuit.connect(lambda: self.on_app_closing('about_to_quit'))
        app.applicationStateChanged.connect(self._on_app_state_changed)

    def _on_app_state_changed(self, state) -> None:
        self._log(lambda: self._emit(
            AppFocus(active=state == Qt.ApplicationState.ApplicationActive)))

    def _env_info(self) -> dict:
        env = {'python': sys.version.split()[0], 'platform': platform.platform()}
        try:
            env['torch'] = str(torch.__version__)
            env['cuda_available'] = bool(torch.cuda.is_available())
            env['cuda'] = str(torch.version.cuda) if torch.version.cuda else None
            env['gpu'] = str(torch.cuda.get_device_name(0)) if env['cuda_available'] else None
        except Exception as e:
            env['torch_error'] = repr(e)
        return env

    def _refresh_model(self, descriptor: ModelDescriptor, cause: str) -> None:
        """Emit model_activated when a role's descriptor id changed (call via _log)."""
        if self._model_ids.get(descriptor.role) == descriptor.id:
            return
        self._model_ids[descriptor.role] = descriptor.id
        self.bus.set_model(descriptor.role, descriptor.id)
        self._emit(ModelActivated(role=descriptor.role, descriptor=descriptor.to_dict(),
                                  cause=cause))

    def _mask_first_seen(self, frame: int, mask) -> None:
        """Emit mask_first_seen for objects in a disk-loaded mask unknown to provenance."""
        objs = self.provenance.unknown(int(frame), sorted(measure.areas(mask)))
        if objs:
            self._emit(MaskFirstSeen(frame=int(frame), objs=objs))

    def on_app_closing(self, reason: str) -> None:
        """Window close / aboutToQuit (whichever first): one session_end, then persist."""
        try:  # a SAM server we started must not outlive the GUI
            self._cancel_sam_start()
            self.sam_server.stop()
        except Exception as e:  # noqa: BLE001 - closing must go on
            print(f'SAM server stop failed: {e}', file=sys.stderr)
        if not self.bus.active:
            return
        # pending audit state first, each step on its own (a failure must not skip the others)
        for step in (self._flush_brush_size,
                     lambda: self._close_brush_stroke('session_end'),
                     lambda: self._end_click_session('app_closing')):
            self._log(step)
        self._emit(SessionEnd(reason=reason))
        self.bus.stop()
        for fn in (self.provenance.save, self._recorder.close):
            try:
                fn()
            except Exception as e:
                self.bus.report_error(f'event log shutdown failed: {e!r}')

    def _build_barrier_mask(
        self,
        obj_id: int,
        frame_idx: int
    ) -> torch.Tensor | None:
        """
        Constrói uma máscara booleana (H, W) na GPU representando a polyline
        de contenção do objeto `obj_id` no frame `frame_idx`.

        Retorna None se não houver âncoras válidas para este objeto/frame.

        Args:
            obj_id:       ID do objeto cujas âncoras serão usadas.
            frame_idx:    Índice do frame a ser avaliado.
        """
        points_xy: list[tuple[int, int]] = []

        for (t, x, y) in self.negative_anchors.get(obj_id, []):
            if t == frame_idx:
                points_xy.append((int(x), int(y)))

        if len(points_xy) < 2:
            # Com menos de 2 pontos não há linha — sem barreira.
            return None

        # Desenha a polyline em uma máscara numpy (CPU) usando OpenCV.
        # isClosed=False: parede aberta (fence), não fecha o polígono.
        barrier_np = np.zeros((self.h, self.w), dtype=np.uint8)
        pts_array = np.array(points_xy, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(barrier_np, [pts_array], isClosed=False, color=1, thickness=2)

        # Converte para tensor booleano na GPU — operação única, sem loop de pixels.
        barrier_torch = torch.from_numpy(barrier_np).bool().to(self.device, non_blocking=True)
        return barrier_torch

    def _apply_polyline_barrier(
        self,
        prob: torch.Tensor,
        obj_id: int,
        frame_idx: int
    ) -> torch.Tensor:
        """
        Aplica a restrição geométrica da polyline ao tensor de probabilidades,
        respeitando o isolamento estrito entre objetos (critério não-destrutivo).

        Apenas o canal do objeto `obj_id` e o background (canal 0) são tocados.
        Todos os demais canais permanecem intactos, garantindo que objetos
        adjacentes consolidados não sofram dano algum.

        Args:
            prob:         Tensor [num_objects+1, H, W] de probabilidades.
            obj_id:       ID do objeto ativo (dono da polyline).
            frame_idx:    Índice do frame atual.

        Returns:
            O tensor `prob` modificado in-place com a barreira aplicada.
        """
        barrier = self._build_barrier_mask(obj_id, frame_idx)

        if barrier is None:
            return prob

        # Garante que o canal do objeto existe no tensor.
        if obj_id >= prob.shape[0]:
            return prob

        # --- CORTE MATEMÁTICO (indexação mascarada, sem loops de pixels) ---
        # Zera probabilidade do objeto-alvo nos pixels da barreira.
        prob[obj_id, barrier] = 0.0
        # Força background nos mesmos pixels.
        prob[0, barrier] = 1.0
        # Todos os outros canais (outros objetos) são preservados intactos.

        return prob

    def on_apply_exclusion_polygon(self) -> None:
        """
        Apaga da máscara do objeto ativo tudo que está DENTRO do polígono
        definido pelos vértices do frame atual. O polígono é fechado
        automaticamente (primeiro vértice conecta ao último).
        """
        obj_id = self.curr_object
        anchors = self.negative_anchors.get(obj_id, [])
        pts = [(int(x), int(y)) for (t, x, y) in anchors if t == self.curr_ti]

        if len(pts) < 3:
            self._log(lambda: self._emit(ExclusionPolygonApplied(
                obj=int(obj_id), frame=int(self.curr_ti), n_vertices=len(pts), ok=False)))
            self.gui.text("Exclusion polygon requires at least 3 vertices.")
            return
        event_before = self._log_capture(lambda: self.curr_mask.copy())

        # Rasteriza o polígono preenchido — cv2.fillPoly fecha automaticamente
        exclusion_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        pts_array = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(exclusion_mask, [pts_array], color=1)

        # Remove apenas os pixels do objeto ativo dentro do polígono
        # Objetos adjacentes não são tocados
        self.curr_mask[(exclusion_mask == 1) & (self.curr_mask == obj_id)] = 0

        self.curr_prob = index_numpy_to_one_hot_torch(
            self.curr_mask, self.num_objects + 1
        ).to(self.device, non_blocking=True)

        self.save_current_mask()
        self._log(lambda: self._emit_mask_edit(ExclusionPolygonApplied, obj_id, event_before,
                                               n_vertices=len(pts), ok=True))
        self.show_current_frame()
        self.gui.text(
            f"Exclusion polygon applied: Obj {obj_id}, "
            f"{len(pts)} vertices, frame {self.curr_ti}."
        )

    def on_apply_polyline_to_current_frame(self) -> None:
        """
        Aplica imediatamente a polyline do objeto ativo sobre a máscara
        do frame atual. Útil após desenhar a cerca sobre uma máscara
        já existente, sem precisar fazer um novo clique.
        """
        event_before = self._log_capture(lambda: self.curr_mask.copy())
        self.convert_current_image_mask_torch()

        self.curr_prob = self._apply_polyline_barrier(
            self.curr_prob,
            obj_id=self.curr_object,
            frame_idx=self.curr_ti
        )

        # Atualiza máscara numpy, salva e redesenha
        self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
        self.save_current_mask()
        self._log(lambda: self._emit_mask_edit(PolylineApplied, self.curr_object, event_before))
        self.show_current_frame()
        self.curr_frame_dirty = False
        self.gui.text(
            f"Polyline applied to frame {self.curr_ti}, Obj {self.curr_object}."
        )

    def on_load_yolo_json(self):
        file_name = self.gui.open_file('YOLO JSON') # Pode precisar adaptar open_file para aceitar JSON ou usar QFileDialog direto
        if not file_name or not file_name.endswith('.json'):
            return
            
        try:
            with open(file_name, 'r') as f:
                raw_data = json.load(f)
            
            self.yolo_data = {}
            loaded_count = 0
            
            # Mapear nomes de arquivos para índices
            name_to_idx = {name: i for i, name in enumerate(self.res_man.names)}
            
            for key, detections in raw_data.items():
                # O JSON chave pode ser "00000.jpg" ou "00000"
                clean_key = key.replace('.jpg', '').replace('.png', '')
                
                if clean_key in name_to_idx:
                    idx = name_to_idx[clean_key]
                    self.yolo_data[idx] = detections
                    loaded_count += len(detections)
            
            self.gui.text(f"Loaded {loaded_count} detections in {len(self.yolo_data)} frames.")
            self._log(lambda: self._deprecated('yolo', 'load'))
            self.show_current_frame() # Repaint
            
        except Exception as e:
            self.gui.text(f"Error loading JSON: {e}")

    '''
    def apply_brush(self, x: int, y: int, is_eraser: bool):
        if self.curr_mask is None:
            return

        ix, iy = int(x), int(y)
        radius = self.brush_size

        # Cria uma máscara em branco apenas para o traço circular
        stroke = np.zeros_like(self.curr_mask, dtype=np.uint8)
        cv2.circle(stroke, (ix, iy), radius, 1, -1)

        if is_eraser:
            # A borracha apaga apenas os pixels que pertencem ao objeto atualmente selecionado
            self.curr_mask[(stroke == 1) & (self.curr_mask == self.curr_object)] = 0
        else:
            # O pincel preenche os pixels com o ID do objeto atual
            self.curr_mask[stroke == 1] = self.curr_object

        # --- CORREÇÃO: Garante que o tensor da imagem na GPU exista ---
        # (Ele é apagado no update_current_image_fast para salvar memória)
        self.convert_current_image_mask_torch()
            
        self.curr_prob = index_numpy_to_one_hot_torch(self.curr_mask, self.num_objects + 1).to(self.device, non_blocking=True)
        self.curr_frame_dirty = True

        # Renderiza na tela em modo rápido (fast=True) para não travar enquanto arrasta o mouse
        self.show_current_frame(fast=True, invalid_soft_mask=True)
    '''

    def apply_brush(self, x: int, y: int, is_eraser: bool):
        """
        FASE 1 — chamada a cada evento de mouse move.
        100% numpy/CPU. Sem tensores, sem GPU, sem one-hot.
        Meta: < 5ms por chamada em 1080p.
        """
        if self.curr_mask is None:
            return

        # snapshot the mask before the stroke's first dab; later dabs only append points
        if self._event_stroke is None:
            self._event_stroke = self._log_capture(
                lambda: self._open_brush_stroke(x, y, is_eraser))
        else:
            self._log(lambda: self._event_stroke.add(x, y))

        ix, iy = int(x), int(y)
        radius = self.brush_size

        # Aplica o círculo diretamente na máscara numpy
        if is_eraser:
            # cv2.circle com -1 (filled) é implementado em C++ — muito rápido
            temp = np.zeros_like(self.curr_mask, dtype=np.uint8)
            cv2.circle(temp, (ix, iy), radius, 1, -1)
            self.curr_mask[(temp == 1) & (self.curr_mask == self.curr_object)] = 0
        else:
            cv2.circle(self.curr_mask, (ix, iy), radius, self.curr_object, -1)
            # Nota: curr_object é o valor (ID do objeto) pintado diretamente

        self.curr_frame_dirty = True

        # Feedback visual: pinta diretamente no vis_image sem reconstruir nada
        self._fast_vis_brush(ix, iy, radius, is_eraser)

    def _fast_vis_brush(self, ix: int, iy: int, radius: int, is_eraser: bool):
        if self.vis_image is None:
            self.compose_current_im()

        if is_eraser:
            # Bounding box da região afetada
            y1 = max(0, iy - radius)
            y2 = min(self.h, iy + radius + 1)
            x1 = max(0, ix - radius)
            x2 = min(self.w, ix + radius + 1)

            # Máscara circular dentro do bounding box (forma correta do pincel)
            stroke_patch = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            cv2.circle(stroke_patch, (ix - x1, iy - y1), radius, 1, -1)

            # Máscara da região: só pixels do objeto atual E dentro do círculo
            mask_patch = self.curr_mask[y1:y2, x1:x2]
            # Após apply_brush, curr_mask já foi apagado nos pixels do obj atual,
            # então usamos stroke_patch para identificar a região que FOI apagada
            # (pixels que estavam no objeto atual antes do apagamento)
            affected = (stroke_patch == 1)

            # Restaura apenas os pixels afetados para a imagem original (sem overlay)
            self.vis_image[y1:y2, x1:x2][affected] = self.curr_image_np[y1:y2, x1:x2][affected]

            # Reaplicar cor dos outros objetos que existem nessa região (não afetados pela borracha)
            # Isso preserva a visualização dos objetos vizinhos intacta
            for obj_id in np.unique(mask_patch):
                if obj_id == 0:
                    continue  # fundo já está como curr_image_np
                from cutie.utils.palette import davis_palette_np
                r, g, b = davis_palette_np[obj_id % len(davis_palette_np)]
                obj_pixels = (mask_patch == obj_id) & affected
                if obj_pixels.any():
                    self.vis_image[y1:y2, x1:x2][obj_pixels] = [int(r), int(g), int(b)]

        else:
            from cutie.utils.palette import davis_palette_np
            palette_idx = self.curr_object % len(davis_palette_np)
            r, g, b = davis_palette_np[palette_idx]
            color = (int(r), int(g), int(b))
            cv2.circle(self.vis_image, (ix, iy), radius, color, -1)

        self.gui.set_canvas(self.vis_image)

    def finish_brush_stroke(self):
        # Garante que a imagem numpy está carregada antes de criar o tensor
        if self.curr_image_np is None or self.curr_image_np.max() == 0:
            self.curr_image_np = self.res_man.get_image(self.curr_ti)
        
        self.curr_image_torch = None  # força recarregamento
        self.convert_current_image_mask_torch()
        self.curr_prob = index_numpy_to_one_hot_torch(
            self.curr_mask, self.num_objects + 1
        ).to(self.device, non_blocking=True)
        self.compose_current_im()
        self.update_canvas()
        self.save_current_mask()
        self.curr_frame_dirty = False
        self._log(lambda: self._close_brush_stroke('release'))

    def on_init_frame_from_yolo(self):
        """
        Inicializa o frame atual processando TODAS as detecções YOLO já carregadas na memória.
        Gera máscaras com SAM e injeta no sistema.
        """
        # 1. Obter candidatos da memória (Hashmap self.yolo_data)
        candidates = self.get_current_yolo_candidates()
        
        if not candidates:
            self.gui.text(f"No YOLO detection loaded for frame {self.curr_ti}.")
            self.gui.text("Tip: Load the JSON via 'YOLO -> Load YOLO JSON' first.")
            return

        # 2. Configuração de Limiares
        # Ajuste este valor conforme a qualidade do seu detector
        CONFIDENCE_THRESHOLD = 0.5
        
        # Filtra e ordena por confiança (do maior para o menor)
        valid_candidates = [c for c in candidates if c.get('confidence', 0) >= CONFIDENCE_THRESHOLD]
        valid_candidates.sort(key=lambda x: x['confidence'], reverse=True)
        
        if not valid_candidates:
            self.gui.text(f"Detections exist, but none with confidence > {CONFIDENCE_THRESHOLD}.")
            return

        self.gui.text(f"Auto-Init: Processing {len(valid_candidates)} objects...")
        self.gui.process_events()

        # 3. Preparar o Canvas Temporário
        # Se já existir máscara no frame (ex: desenhada à mão), começamos dela.
        # Se não, criamos uma vazia.
        if self.curr_mask is not None:
            final_mask = self.curr_mask.copy()
        else:
            final_mask = np.zeros((self.h, self.w), dtype=np.uint8)

        # Determinar o próximo ID disponível
        # Começamos do maior ID presente na máscara atual + 1, ou do ID 1 se estiver vazia.
        current_max_id = int(final_mask.max())
        # Se max for 0 (fundo), começamos do 1. Se for 5, começamos do 6.
        next_obj_id = current_max_id + 1
        
        added_count = 0

        # 4. Loop de Processamento
        for i, det in enumerate(valid_candidates):
            bbox = det['bbox_xyxy']
            class_name = det.get('class_name', 'obj')
            
            # Otimização: Verifica se a caixa já está "muito ocupada" antes de chamar a API
            # Isso economiza tempo de rede se o objeto já estiver segmentado
            # Mas como é só bbox, o cálculo de IoU aqui seria impreciso, melhor deixar a máscara decidir.

            self.gui.text(f" -> SAM generating: {class_name} ({i+1}/{len(valid_candidates)})...")
            self.gui.process_events()

            # Chama o servidor SAM
            # Passamos IDs temporários (-1) para não sujar o histórico de cliques de refinamento
            mask_tensor = self.sam_ctrl.predict_bbox(
                self.curr_image_np, 
                bbox, 
                frame_idx=self.curr_ti, 
                obj_id=next_obj_id
            )

            if mask_tensor is not None:
                # Converter Tensor (0.0-1.0) para Máscara Booleana Numpy
                mask_bool = mask_tensor.squeeze().cpu().numpy() > 0.5
                
                # --- Lógica de Sobreposição (Overlap) ---
                # Verifica quantos pixels da nova máscara cairiam em cima de objetos já existentes
                overlap = np.logical_and(final_mask > 0, mask_bool)
                overlap_area = np.sum(overlap)
                mask_area = np.sum(mask_bool)
                
                # Se a nova máscara for > 50% coberta por coisas que já existem, ignoramos.
                # Isso evita duplicatas se o YOLO detectou o mesmo cano duas vezes.
                if mask_area > 0 and (overlap_area / mask_area) < 0.5:
                    
                    # 5. Expandir capacidade do Cutie se necessário
                    # Se vamos adicionar o objeto 10 e o sistema só suporta 5, precisamos expandir
                    if next_obj_id > self.num_objects:
                        self.num_objects = next_obj_id
                        self.cfg['num_objects'] = self.num_objects
                        self.gui.object_dial.setMaximum(self.num_objects)
                        self.res_man.add_object_directory(self.num_objects)

                    # 6. Pintar no Canvas
                    final_mask[mask_bool] = next_obj_id
                    
                    # Registrar Label
                    self.object_labels[next_obj_id] = f"{class_name}"
                    
                    next_obj_id += 1
                    added_count += 1
                else:
                    # Opcional: logar que foi ignorado por sobreposição
                    pass

        # 7. Atualizar o Sistema (Cutie e UI)
        if added_count > 0:
            # ids current_max_id+1 .. next_obj_id-1 are exactly the objects painted above
            self._log(lambda: [self._deprecated('yolo', 'init', self.curr_ti, o)
                               for o in range(current_max_id + 1, next_obj_id)])
            self.curr_mask = final_mask
            
            # Recria o tensor de probabilidades (One-Hot) com o novo tamanho e dados
            # Isso é CRÍTICO para o Cutie saber que os objetos existem
            self.curr_prob = index_numpy_to_one_hot_torch(self.curr_mask, self.num_objects + 1).to(
                self.device, non_blocking=True)
            
            self.save_labels()       # Salva os nomes (valves, pipes) no JSON
            self.save_current_mask() # Salva o PNG no disco
            self.show_current_frame() # Atualiza a tela
            
            self.gui.text(f"Success! {added_count} objects initialized on Frame {self.curr_ti}.")
            
            # Muda o foco para o último objeto criado para facilitar edição
            self.hit_number_key(next_obj_id - 1, origin='auto')
        else:
            self._log(lambda: self._deprecated('yolo', 'init', self.curr_ti))
            self.gui.text("Process finished, but no new object was added (overlap or API failure).")

    def on_toggle_yolo(self, checked):
        self.show_yolo_suggestions = checked
        self.show_current_frame()

    def get_current_yolo_candidates(self):
        return self.yolo_data.get(self.curr_ti, [])

    def get_box_index_at(self, x, y):
        """ Retorna o índice da caixa YOLO sob o mouse, ou -1 """
        candidates = self.get_current_yolo_candidates()
        # Itera de trás pra frente (caso haja sobreposição, pega a mais "recente/topo")
        for i in range(len(candidates) - 1, -1, -1):
            box = candidates[i]
            x1, y1, x2, y2 = box['bbox_xyxy']
            if x1 <= x <= x2 and y1 <= y <= y2:
                return i
        return -1

    def get_yolo_box_rect(self, idx):
        candidates = self.get_current_yolo_candidates()
        if 0 <= idx < len(candidates):
            return candidates[idx]['bbox_xyxy']
        return None

    def remove_yolo_candidate(self, idx):
        if self.curr_ti in self.yolo_data:
             if 0 <= idx < len(self.yolo_data[self.curr_ti]):
                 self.yolo_data[self.curr_ti].pop(idx)
                 self.gui.main_canvas.update()

    def accept_yolo_candidate(self, idx):
        candidates = self.get_current_yolo_candidates()
        if idx < 0 or idx >= len(candidates):
            return
            
        box = candidates[idx]
        x1, y1, x2, y2 = box['bbox_xyxy']
        class_name = box.get('class_name', 'Unknown')
        
        # 1. Cria novo objeto e configura label
        self.on_add_object(origin='auto')
        curr_id = self.curr_object
        self._log(lambda: self._deprecated('yolo', 'accept', self.curr_ti, curr_id))
        self.object_labels[curr_id] = class_name
        self.gui.update_object_label(class_name)
        self.save_labels()
        
        # 2. Gera a Máscara
        if self.active_model_name in SAM_MODELS:
            self.gui.text("Sending box to the SAM server...")
            self.gui.process_events()
            
            image_np = self.curr_image_np 
            bbox = [x1, y1, x2, y2]
            
            mask_tensor = self.sam_ctrl.predict_bbox(
                image_np, 
                bbox, 
                frame_idx=self.curr_ti, 
                obj_id=curr_id
            )
        
            if mask_tensor is not None:
                
                if self.curr_prob is None:
                    self.convert_current_image_mask_torch()
                
                prob_map = self.curr_prob.clone()
                
                prob_map[curr_id] = mask_tensor

                self.interacted_prob = aggregate_wbg(prob_map[1:], keep_bg=True, hard=True)
                
                self.update_interacted_mask()
                self.gui.text(f"SAM mask received for object {curr_id}.")
            else:
                self.gui.text("Error getting mask from SAM.")
                
        else:
            self._event_yolo_edit_pending = True  # the bbox click goes as via='yolo'
            try:
                self.on_bbox_complete(x1, y1, x2, y2)
            finally:
                self._event_yolo_edit_pending = False
        
        self.remove_yolo_candidate(idx)
        
    def set_app_mode(self, mode: str):
        if mode not in ['annotation', 'view', 'connection']:
            return

        old_mode = self.app_mode
        self.app_mode = mode
        if old_mode != mode:
            self._log(lambda: self._emit(ModeChanged(old=old_mode, new=mode)))
        self.gui.text(f"Mode changed to: {mode}")

        if mode in ['view', 'connection']:
            self.reset_this_interaction(cause='mode_change')

        self.gui.toggle_mode_ui(mode)

        if mode == 'connection':
            self.gui.update_connections_ui(self.curr_object)
            self._refresh_possible_connections_ui(self.curr_object)

    def set_selection_tool(self, tool: str):
        old_tool = self.selection_tool
        self.selection_tool = tool
        if old_tool != tool:
            self._log(lambda: self._emit(ToolChanged(old=old_tool, new=tool)))
        self.gui.text(f"Selection tool: {tool}")

    def on_bbox_complete(self, x1, y1, x2, y2):
        """
        Chamado quando o usuário solta o mouse após desenhar um retângulo.
        Converte a caixa em um clique no centro.
        """
        self._log(lambda: self._emit(BboxDrawn(
            x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
            discarded=bool(abs(x2 - x1) < 2 or abs(y2 - y1) < 2))))
        event_yolo = self._event_yolo_edit_pending  # reset even if the box is discarded
        self._event_yolo_edit_pending = False
        # Evita caixas muito pequenas (cliques acidentais arrastados)
        if abs(x2 - x1) < 2 or abs(y2 - y1) < 2:
            return

        # Calcula o centro
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        self.gui.text(f"Bounding Box detected: Center ({center_x:.1f}, {center_y:.1f})")

        # Envia como um clique esquerdo (positivo)
        # Reutiliza a lógica existente de clique
        self._event_click_via = 'yolo' if event_yolo else 'bbox_center'
        try:
            self.click_fn('left', center_x, center_y)
        finally:
            self._event_click_via = 'direct'

    def get_object_info_at(self, x: float, y: float) -> str:
        """
        Retorna uma string com ID e Label do objeto na coordenada x, y.
        Retorna None se for fundo ou inválido.
        """
        if self.curr_mask is None:
            return None

        ix, iy = int(x), int(y)
        
        # Garante que está dentro dos limites da imagem
        if 0 <= iy < self.h and 0 <= ix < self.w:
            obj_id = self.curr_mask[iy, ix]
            
            if obj_id > 0:
                lbl = self.object_labels.get(obj_id, "No Label")
                mod = self.object_models.get(obj_id, "")
                siz = self.object_sizes.get(obj_id, "")
                
                # Creates a string in the following pattern (ID: 1 | Butterfly Valve | VPI 54059 | DN200)
                info = f"ID: {obj_id} | {lbl}"
                if mod: info += f" | {mod}"
                if siz: info += f" | {siz}"
                
                return info
                
        return None

    def load_sizes(self):
        if path.exists(self.sizes_file_path):
            try:
                with open(self.sizes_file_path, 'r') as f:
                    loaded_data = json.load(f)
                    self.object_sizes = {int(k): v for k, v in loaded_data.items()}
                log.info(f"Loaded {len(self.object_sizes)} object sizes from {self.sizes_file_path}")
            except Exception as e:
                log.error(f"Failed to load sizes: {e}")

    def save_sizes(self):
        try:
            with open(self.sizes_file_path, 'w') as f:
                json.dump(self.object_sizes, f, indent=4)
        except Exception as e:
            self.gui.text(f"Error saving sizes: {e}")

    def load_workspace_config(self):
        if path.exists(self.workspace_config_path):
            try:
                with open(self.workspace_config_path, 'r') as f:
                    data = json.load(f)
                    self.scale_factor = data.get('scale_factor', None)
                    # Ausente => True: workspaces antigos mantêm o comportamento legado.
                    flag = data.get('use_inverted_flag', True)
                    if not isinstance(flag, bool):
                        # Edição manual tipo "false": bool("false") seria True.
                        flag = str(flag).strip().lower() not in ('false', '0', 'no', '')
                    self.use_inverted_flag = flag
                log.info(f"Loaded workspace scale factor: {self.scale_factor}")
            except Exception as e:
                log.error(f"Failed to load workspace config: {e}")

    def save_workspace_config(self, value: float):
        try:
            data = {}
            if path.exists(self.workspace_config_path):
                try:
                    with open(self.workspace_config_path, 'r') as f:
                        data = json.load(f)
                except Exception as e:
                    log.error(f"Failed to read workspace config before saving: {e}")
            data["scale_factor"] = value
            with open(self.workspace_config_path, 'w') as f:
                json.dump(data, f, indent=4)
            self.scale_factor = value
            log.info(f"Saved workspace scale factor: {value}")
        except Exception as e:
            self.gui.text(f"Error saving workspace config: {e}")

    def on_configure_scale(self):
        value = self.gui.open_scale_dialog(self.scale_factor)
        if value is not None:
            event_old = self.scale_factor
            self.save_workspace_config(value)
            self._log(lambda: self._setting_changed('scale_factor', event_old, self.scale_factor))
            self.gui.text(f"Scale configured: {value} mm")

    def on_size_changed(self):
        event_before = self._log_capture(lambda: self._attribute_before(self.object_sizes))
        new_size = self.gui.object_size_edit.text().strip()
        
        if new_size.isdigit():
            new_size = f"DN{new_size}"
            self.gui.update_object_size(new_size)
        
        if not new_size:
            if self.curr_object in self.object_sizes:
                del self.object_sizes[self.curr_object]
                self.gui.text(f"Removed size for object {self.curr_object}")
        else:
            self.object_sizes[self.curr_object] = new_size
            self.gui.text(f"Set size for object {self.curr_object} to: {new_size}")
        self._log(lambda: self._attribute_changed('size', self.object_sizes, event_before))
            
        self.save_sizes()

    def load_labels(self):
        if path.exists(self.labels_file_path):
            try:
                with open(self.labels_file_path, 'r') as f:
                    loaded_data = json.load(f)
                    # JSON keys are strings, convert them back to int
                    self.object_labels = {int(k): v for k, v in loaded_data.items()}
                log.info(f"Loaded {len(self.object_labels)} object labels from {self.labels_file_path}")
            except Exception as e:
                log.error(f"Failed to load labels: {e}")

    def save_labels(self):
        try:
            with open(self.labels_file_path, 'w') as f:
                json.dump(self.object_labels, f, indent=4)
            # self.gui.text(f"Saved labels to {self.labels_file_path}")
        except Exception as e:
            self.gui.text(f"Error saving labels: {e}")

    def load_models(self):
        if path.exists(self.models_file_path):
            try:
                with open(self.models_file_path, 'r') as f:
                    data = json.load(f)
                    self.object_models = {int(k): v for k, v in data.items()}
                log.info(f"Loaded {len(self.object_models)} models.")
            except Exception as e:
                log.error(f"Failed to load models: {e}")

    def save_models(self):
        try:
            with open(self.models_file_path, 'w') as f:
                json.dump(self.object_models, f, indent=4)
        except Exception as e:
            self.gui.text(f"Error saving models: {e}")

    def on_model_changed(self):
        event_before = self._log_capture(lambda: self._attribute_before(self.object_models))
        text = self.gui.object_model_edit.text().strip()
        
        if not text:
            if self.curr_object in self.object_models:
                del self.object_models[self.curr_object]
                self.gui.text(f"Removed model for object {self.curr_object}")
        else:
            self.object_models[self.curr_object] = text
            self.gui.text(f"Set model for object {self.curr_object} to: {text}")
        self._log(lambda: self._attribute_changed('model', self.object_models, event_before))
            
        self.save_models()

    def load_references(self):
        if path.exists(self.references_file_path):
            try:
                with open(self.references_file_path, 'r') as f:
                    data = json.load(f)
                    self.object_references = {int(k): v for k, v in data.items()}
            except Exception as e:
                log.error(f"Failed to load references: {e}")

    def save_references(self):
        try:
            with open(self.references_file_path, 'w') as f:
                json.dump(self.object_references, f, indent=4)
        except Exception as e:
            self.gui.text(f"Error saving references: {e}")

    def on_reference_changed(self, state):
        is_ref = (state == 2) # Qt.CheckState.Checked
        event_before = self._log_capture(lambda: self._attribute_before(self.object_references))
        self.object_references[self.curr_object] = is_ref
        self._log(lambda: self._attribute_changed('reference', self.object_references,
                                                  event_before))
        self.save_references()
        status = "Reference" if is_ref else "Not a reference"
        self.gui.text(f"Object {self.curr_object}: {status}")

    def load_inverted(self):
        if not self.use_inverted_flag:
            return
        if path.exists(self.inverted_file_path):
            try:
                with open(self.inverted_file_path, 'r') as f:
                    data = json.load(f)
                    # Converte de volta as chaves para inteiros e os valores para booleanos
                    self.object_inverted = {int(k): bool(v) for k, v in data.items()}
            except Exception as e:
                log.error(f"Failed to load inverted definitions: {e}")

    def save_inverted(self):
        if not self.use_inverted_flag:
            return
        try:
            with open(self.inverted_file_path, 'w') as f:
                json.dump(self.object_inverted, f, indent=4)
        except Exception as e:
            self.gui.text(f"Error saving inverted definition: {e}")

    def on_inverted_changed(self, state):
        # 2 representa o estado "Checked" no PySide6/PyQt
        is_inverted = (state == 2)
        event_before = self._log_capture(lambda: self._attribute_before(self.object_inverted))
        self.object_inverted[self.curr_object] = is_inverted
        self._log(lambda: self._attribute_changed('inverted', self.object_inverted,
                                                  event_before))
        self.save_inverted()
        
        status = "Inverted" if is_inverted else "Normal"
        self.gui.text(f"Object {self.curr_object} set to: {status}")

    def on_fast_click_toggled(self, state):
        is_fast = (state == 2)  # Qt.CheckState.Checked
        if hasattr(self.click_ctrl, 'set_fast_mode'):
            self.click_ctrl.set_fast_mode(is_fast)
            self.gui.text(f"Fast click mode {'enabled' if is_fast else 'disabled'}.")
            self._log(lambda: self._refresh_model(self.click_ctrl.describe(), 'fast_mode'))
        else:
            self.gui.text("Fast mode is not supported by the current segmenter.")

    def initialize_networks(self) -> None:
        download_models_if_needed()
        self.cutie = CUTIE(self.cfg).eval().to(self.device)
        # Update num_objects in cfg before loading weights if it changed
        model_weights = torch.load(self.cfg.weights, map_location=self.device, weights_only=True)
        self.cutie.load_weights(model_weights)

        self.ritm_ctrl = ClickController(self.cfg.ritm_weights, device=self.device)
        self.sam_settings = SamServerSettings.from_cfg(self.cfg)
        self.sam_server = SamServerManager(self.sam_settings)
        self.sam_ctrl = SAMClickController(self.sam_settings.url, device=self.device)
        self._sam_pending = None  # {choice, roles, deadline} while a server starts
        self._sam_timer = QTimer()
        self._sam_timer.setInterval(1000)
        self._sam_timer.timeout.connect(self._poll_sam_server)
        self.click_ctrl = self.ritm_ctrl
        self.active_propagator = 'Cutie'  # or a SAM_MODELS key

    # --- model selection: RITM / Cutie in-process, SAM through servers/sam_server ---
    def set_segmentation_model(self, choice: str):
        """Click model menu: 'RITM', 'SAM3' or 'SAM2.1'."""
        if choice == 'RITM':
            self._drop_sam_request('clicker')
            self._activate_clicker(self.ritm_ctrl, 'RITM', 'RITM (local)')
        elif choice in SAM_MODELS:
            self._request_sam('clicker', choice)
        else:
            raise ValueError(f'unknown segmentation model {choice!r}')

    def set_propagator(self, choice: str):
        """Propagation menu: 'Cutie' or 'SAM3'. The new propagator starts with empty memory."""
        if self.propagating:
            self.gui.text("Pause the propagation before changing the propagator.")
            self._sync_model_menu()
        elif choice == 'Cutie':
            self._drop_sam_request('propagator')
            self._use_cutie()
        elif choice == 'SAM3':
            self._request_sam('propagator', choice)
        else:
            raise ValueError(f'unknown propagator {choice!r}')

    def _request_sam(self, role: str, choice: str):
        """Activate ``choice`` for ``role``, starting its server first if none answers.

        One server serves both roles, with one model. Until it is ready the current model
        stays active; a role that was using a server being replaced falls back to local.
        """
        if self.propagating:
            self.gui.text("Pause the propagation before changing the model.")
            self._sync_model_menu()
            return
        if self._sam_pending is not None and self._sam_pending['choice'] == choice:
            self._sam_pending['roles'].add(role)
            self._sync_model_menu()
            return
        self._cancel_sam_start()
        settings, label = self.sam_settings, SAM_MODELS[choice]['label']
        info = self._sam_info(settings.url)
        problem = None
        if (info is not None and info.get('name') == expected_name(choice, settings)
                and not self.sam_server.outdated(choice)):
            self._sam_ready(role, choice, info, settings.url)
            return
        if info is not None and not self.sam_server.running():
            problem = (f"Port {settings.port} already serves {info.get('name')!r}, a server "
                       f"SCutie did not start. Stop it or change the port in Environment "
                       f"settings -> SAM server.")
        elif info is None and not settings.autostart:
            problem = (f"No SAM server at {settings.url}. Enable auto-start in Environment "
                       f"settings -> SAM server, or run: make sam-server "
                       f"MODEL={SAM_MODELS[choice]['model']}")
        else:
            self._fall_back_to_local(f'replaced by {label}')
            try:
                self.sam_server.start(choice)
            except OSError as exc:
                problem = f"Could not start the SAM server: {exc}"
        if problem:
            self.gui.text(problem)
        else:
            self._sam_pending = {'choice': choice, 'roles': {role}, 'url': settings.url,
                                 'deadline': time.monotonic() + SAM_START_TIMEOUT_S}
            self._sam_timer.start()
            self.gui.text(f"Starting the {label} server in env '{settings.env}' (loading the "
                          f"model takes up to a minute; {self.active_model_name} and "
                          f"{self.active_propagator} stay active meanwhile)…")
        self._sync_model_menu()

    def _sam_info(self, url: str) -> Optional[dict]:
        try:
            return SAMClickController(url).server_info()
        except SamServerError:
            return None

    def _sam_ready(self, role: str, choice: str, info: dict, url: str):
        label = SAM_MODELS[choice]['label']
        if role == 'clicker':
            self.sam_ctrl = SAMClickController(url, device=self.device)
            self._activate_clicker(self.sam_ctrl, choice, f"{label} (server, {info['name']})")
        elif not info.get('propagation'):
            self.gui.text(f"The server at {url} cannot propagate; restart it.")
            self._sync_model_menu()
        else:
            self._activate_propagator(SamPropagator(
                url, info, lambda: (int(self.curr_ti), int(self.T), self.propagate_direction,
                                    int(self.num_objects)), device=self.device), choice)

    def _fall_back_to_local(self, why: str):
        """The server is about to go away: stop using it."""
        if self.active_model_name in SAM_MODELS:
            self._activate_clicker(self.ritm_ctrl, 'RITM', f'RITM (local); SAM server {why}')
        if self.active_propagator in SAM_MODELS:
            self._use_cutie()

    def _use_cutie(self):
        self._activate_propagator(InferenceCore(self.cutie, self.cfg), 'Cutie')

    def _sync_model_menu(self):
        pending = self._sam_pending or {'roles': ()}
        self.gui.sync_model_menu(self.active_model_name, self.active_propagator,
                                 {role: pending['choice'] for role in pending['roles']})

    def _drop_sam_request(self, role: str):
        if self._sam_pending is not None:
            self._sam_pending['roles'].discard(role)
            if not self._sam_pending['roles']:
                self._cancel_sam_start()

    def _cancel_sam_start(self):
        if self._sam_pending is not None:
            self._sam_timer.stop()
            self._sam_pending = None
            self.sam_server.stop()

    def _poll_sam_server(self):
        pending = self._sam_pending
        if pending is None:
            self._sam_timer.stop()
            return
        if self.propagating:  # switch only between runs
            return
        label = SAM_MODELS[pending['choice']]['label']
        info = self._sam_info(pending['url']) if self.sam_server.running() else None
        if info is not None:
            self._sam_timer.stop()
            self._sam_pending = None
            for role in sorted(pending['roles']):
                self._sam_ready(role, pending['choice'], info, pending['url'])
        elif not self.sam_server.running() or time.monotonic() > pending['deadline']:
            self._cancel_sam_start()
            self.gui.text(f"The {label} server did not start. Log "
                          f"({self.sam_server.log_path}):\n{self.sam_server.log_tail()}")
            self._sync_model_menu()

    def _activate_clicker(self, new_ctrl, name: str, label: str):
        if self.interaction is not None:  # clicks of one session come from one model
            self._log(lambda: self._end_click_session('model_switch'))
            self.complete_interaction()
        self.click_ctrl.unanchor()
        self.click_ctrl = new_ctrl
        self.click_ctrl.unanchor()
        self.active_model_name = name
        self._sync_model_menu()
        self.gui.text(f"Model changed to: {label}")
        self._log(lambda: self._refresh_model(self.click_ctrl.describe(), 'model_switch'))

    def _activate_propagator(self, processor, name: str):
        self.processor.clear_memory()
        self.processor = processor
        if 'cuda' in self.device:
            torch.cuda.empty_cache()  # the SAM server needs what the old memory bank held
        self.active_propagator = name
        self._last_propagation_num_objects = self.num_objects
        self._sync_model_menu()
        self.update_memory_gauges()
        self.gui.text(f"Propagator changed to: {name} (its memory starts empty)")
        self._log(lambda: self._refresh_model(self._describe_propagator(), 'model_switch'))

    def _describe_propagator(self) -> ModelDescriptor:
        if self.active_propagator in SAM_MODELS:
            return self.processor.describe()
        return describe_cutie(self.cfg, str(self.device))

    def update_sam_settings(self, **changes):
        """Environment settings -> SAM server; applies at the next SAM model selection."""
        if all(getattr(self.sam_settings, key) == value for key, value in changes.items()):
            return  # the fields also report a plain focus loss
        for key, value in changes.items():
            setattr(self.sam_settings, key, value)
        if self.sam_server.running():
            self.gui.text("SAM server settings changed; pick the SAM model again to apply.")

    def stop_sam_server(self):
        if self.propagating:
            self.gui.text("Pause the propagation before stopping the SAM server.")
            return
        ours = self.sam_server.proc is not None  # starting, running or crashed
        self._cancel_sam_start()
        if ours:
            self._fall_back_to_local('stopped')
            self.sam_server.stop()
        else:
            self.gui.text("No SAM server started by SCutie is running.")
        self._sync_model_menu()

    def hit_number_key(self, number: int, *, origin: str = 'other'):
        # origin (key | list | dial | pick | auto) is keyword-only so no Qt signal argument can
        # land in it
        number = int(number)

        if number == self.curr_object:
            return

        old_object = self.curr_object
        if self._event_stroke is not None:  # a stroke open across the switch ends here
            self._log(lambda: self._close_brush_stroke('object_change'))
        self._log(lambda: self._emit(ObjectSelected(
            old=int(old_object), new=number, origin=origin,
            source='auto' if origin == 'auto' else 'user')))

        if hasattr(self.click_ctrl, 'reset_context'):
            self.click_ctrl.reset_context()

        self.curr_object = number
        self.gui.object_dial.setValue(number)
        if self.click_ctrl is not None:
            self.click_ctrl.unanchor()
        self.gui.text(f'Current object changed to {number}.')
        self.gui.set_object_color(number)
        self.show_current_frame()
        self.gui.update_object_label(self.object_labels.get(self.curr_object, ""))
        self.gui.update_object_model(self.object_models.get(self.curr_object, ""))
        self.gui.update_object_size(self.object_sizes.get(self.curr_object, ""))
        self.gui.update_object_reference(self.object_references.get(self.curr_object, False))
        self.gui.update_object_inverted(self.object_inverted.get(self.curr_object, False))
        self.gui.update_connections_ui(number)
        self._refresh_possible_connections_ui(number)
        self.gui.update_propagate_selected_state(number > 0)

    def _click_failed(self, exc: Exception, is_new_interaction: bool):
        if is_new_interaction:  # the next click must start over, polyline anchors included
            self._log(lambda: self._end_click_session('other'))
            self.complete_interaction()
        self.gui.text(f'Click failed, mask unchanged. {exc}')

    def click_fn(self, action: Literal['left', 'right', 'middle', 'pick'], x: int, y: int):
        if self.propagating:
            self._log(lambda: self._click_ignored('propagating', x, y))
            return

        if self.app_mode == 'connection':
            self.on_connection_click(action, x, y)
            return

        if self.app_mode == 'view':
            if action in ['left', 'right']:
                self._log(lambda: self._click_ignored('view_mode', x, y))
                self.gui.text("Editing is locked in this mode.")
                return

        if action == 'pick':
            target_object = self.curr_mask[int(y), int(x)]

            if target_object == 0:
                self.gui.text("Background clicked. No object selected.")
                return

            self.gui.text(f"Object {target_object} selected by click.")
            self.hit_number_key(target_object, origin='pick')
            return

        if action == 'track_negative':
            # Armazena o vértice na cerca do objeto ATUALMENTE ativo.
            # Estrutura por objeto garante isolamento total entre restrições.
            if self.curr_object not in self.negative_anchors:
                self.negative_anchors[self.curr_object] = []
            self.negative_anchors[self.curr_object].append((self.curr_ti, x, y))
            n = len(self.negative_anchors[self.curr_object])
            self._log(lambda: self._emit(PolylineVertexAdded(
                obj=int(self.curr_object), frame=int(self.curr_ti), x=float(x), y=float(y), n=n)))
            self.gui.text(
                f"Vertex {n} of the fence for Obj {self.curr_object} "
                f"at ({int(x)}, {int(y)}) frame {self.curr_ti}."
            )
            # Redesenha imediatamente para mostrar o vértice e a polyline.
            self.gui.main_canvas.update()
            return
            
        last_interaction = self.interaction
        new_interaction = None

        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            if action in ['left', 'right']:
                self.convert_current_image_mask_torch()
                image = self.curr_image_torch
                
                # Verifica se é a primeira vez que estamos clicando neste objeto
                is_new_interaction = (last_interaction is None or last_interaction.tar_obj != self.curr_object)
                
                if is_new_interaction:
                    if last_interaction is not None:
                        self._log(lambda: self._end_click_session('object_change'))
                    self.complete_interaction()
                    self.click_ctrl.unanchor()
                    new_interaction = ClickInteraction(image, self.curr_prob, (self.h, self.w),
                                                       self.click_ctrl, self.curr_object)
                    self.interaction = new_interaction
                    self._log(lambda: self._start_click_session(self.curr_object, self.curr_ti))

                event_before = self._log_capture(self._curr_object_snapshot)
                t_push = time.perf_counter()
                # 1. Aplica o seu clique atual (ex: Botão Esquerdo no cano)
                try:
                    self.interaction.push_point(x, y, is_neg=(action == 'right'))
                except SamServerError as exc:
                    self._click_failed(exc, is_new_interaction)
                    return
                t_pushed = time.perf_counter()

                # Persiste o clique real do usuário. Fica ANTES da injeção de
                # âncoras da polyline abaixo — âncoras não são cliques reais e
                # não devem entrar em clicks.json.
                self.record_click(self.curr_object, self.curr_ti, x, y,
                                  is_neg=(action == 'right'), dims=[self.h, self.w])

                t_predict = time.perf_counter()
                # 2. INJEÇÃO INTELIGENTE: Passa os vértices da polyline deste
                # objeto para o RITM como cliques negativos (hints de limite).
                if is_new_interaction:
                    anchors_for_obj = self.negative_anchors.get(self.curr_object, [])
                    for (t, ax, ay) in anchors_for_obj:
                        if t == self.curr_ti:
                            try:
                                self.interaction.push_point(ax, ay, is_neg=True)
                            except SamServerError as exc:
                                self._click_failed(exc, is_new_interaction)
                                return

                self.interacted_prob = self.interaction.predict().to(self.device, non_blocking=True)
                t_predicted = time.perf_counter()
                event_after_model = self._log_capture(
                    lambda: self._click_after_model(self.curr_object))
                
                # ==========================================================
                # 3. BARREIRA GEOMÉTRICA (POLYLINE — CRITÉRIO DE ISOLAMENTO)
                # Aplica apenas sobre o canal do objeto atual.
                # Objetos adjacentes consolidados não são tocados.
                # ==========================================================
                self.interacted_prob = self._apply_polyline_barrier(
                    self.interacted_prob,
                    obj_id=self.curr_object,
                    frame_idx=self.curr_ti
                )
                # ==========================================================

                self.update_interacted_mask()
                self.update_gpu_gauges()
                self._log(lambda: self._emit_click(
                    event_before, event_after_model, x, y, positive=(action == 'left'),
                    latency_ms=1000 * ((t_pushed - t_push) + (t_predicted - t_predict)),
                    new_session=is_new_interaction))

        '''
        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            if action in ['left', 'right']:
                # left: positive click
                # right: negative click
                self.convert_current_image_mask_torch()
                image = self.curr_image_torch
                if (last_interaction is None or last_interaction.tar_obj != self.curr_object):
                    # create new interaction is needed
                    self.complete_interaction()
                    self.click_ctrl.unanchor()
                    new_interaction = ClickInteraction(image, self.curr_prob, (self.h, self.w),
                                                       self.click_ctrl, self.curr_object)
                    if new_interaction is not None:
                        self.interaction = new_interaction

                self.interaction.push_point(x, y, is_neg=(action == 'right'))
                self.interacted_prob = self.interaction.predict().to(self.device, non_blocking=True)

                # ==========================================================
                # NOVA BARREIRA FÍSICA IMEDIATA (FRAME ESTÁTICO)
                # ==========================================================
                if hasattr(self, 'negative_anchors') and self.negative_anchors:
                    radius = 5 # Espessura do corte da barreira
                    for anchor in self.negative_anchors:
                        t, ax, ay = anchor
                        if t == self.curr_ti: # Só aplica as barreiras deste frame
                            ix, iy = int(ax), int(ay)
                            if 0 <= ix < self.w and 0 <= iy < self.h:
                                y_min = max(0, iy - radius)
                                y_max = min(self.h, iy + radius)
                                x_min = max(0, ix - radius)
                                x_max = min(self.w, ix + radius)
                                
                                # Zera fisicamente a probabilidade da máscara passar por aqui
                                self.interacted_prob[1:, y_min:y_max, x_min:x_max] = 0.0
                                # Força esse pedaço a ser classificado como Fundo
                                self.interacted_prob[0, y_min:y_max, x_min:x_max] = 1.0
                # ==========================================================

                self.update_interacted_mask()
                self.update_gpu_gauges()

            elif action == 'middle':
                # middle: select a new visualization object
                target_object = self.curr_mask[int(y), int(x)]
                if target_object in self.vis_target_objects:
                    self.vis_target_objects.remove(target_object)
                else:
                    self.vis_target_objects.append(target_object)
                self.gui.text(f'Overlay target(s) changed to {self.vis_target_objects}')
                self.show_current_frame()
                return
            else:
                raise NotImplementedError
        '''

    def load_current_image_mask(self, no_mask: bool = False):
        self.curr_image_np = self.res_man.get_image(self.curr_ti)
        self.curr_image_torch = None

        if not no_mask:
            loaded_mask = self.res_man.get_mask(self.curr_ti)
            if loaded_mask is None:
                self.curr_mask.fill(0)
            else:
                self.curr_mask = loaded_mask.copy()
                
                max_id_in_mask = int(self.curr_mask.max())
                if max_id_in_mask > self.num_objects:
                    self.gui.text(f"Mask has object {max_id_in_mask}. Updating object count from {self.num_objects}.")
                    for new_id in range(self.num_objects + 1, max_id_in_mask + 1):
                        self.res_man.add_object_directory(new_id)
                    
                    self.num_objects = max_id_in_mask
                    self.cfg['num_objects'] = self.num_objects
                    self.gui.object_dial.setMaximum(self.num_objects)
                    self.gui.text(f"Object count set to {self.num_objects}.")

                self._log(lambda: self._mask_first_seen(self.curr_ti, self.curr_mask))

            self.curr_prob = None

    def convert_current_image_mask_torch(self, no_mask: bool = False):
        if self.curr_image_torch is None:
            self.curr_image_torch = to_tensor(self.curr_image_np).to(self.device, non_blocking=True)

        if self.curr_prob is None and not no_mask:
            self.curr_prob = index_numpy_to_one_hot_torch(self.curr_mask, self.num_objects + 1).to(
                self.device, non_blocking=True)

    def compose_current_im(self):
        self.vis_image = get_visualization(self.vis_mode, self.curr_image_np, self.curr_mask,
                                           self.overlay_layer, self.vis_target_objects)

    def update_canvas(self):
        display = self.vis_image
        if self.app_mode == 'connection' and self.curr_mask is not None:
            from cutie.utils.palette import davis_palette_np
            from gui.spotlight import spotlight
            display = spotlight(self.curr_image_np, self.curr_mask, self.curr_object,
                                self.object_connections.get(self.curr_object, []),
                                davis_palette_np, getattr(self.gui, 'hover_obj', None))
        self.gui.set_canvas(display)

    def update_current_image_fast(self, invalid_soft_mask: bool = False):
        # fast path, uses gpu. Changes the image in-place to avoid copying
        # thus current_image_torch must be voided afterwards
        # do_no_save_soft_mask is an override to solve #41
        self.vis_image = get_visualization_torch(self.vis_mode, self.curr_image_torch,
                                                 self.curr_prob, self.overlay_layer_torch,
                                                 self.vis_target_objects)
        self.curr_image_torch = None
        self.vis_image = np.ascontiguousarray(self.vis_image)
        save_visualization = self.save_visualization_mode in [
            'Propagation only (higher quality)', 'Always'
        ]
        if save_visualization and not invalid_soft_mask:
            self.res_man.save_visualization(self.curr_ti, self.vis_mode, self.vis_image)
        if self.save_soft_mask and not invalid_soft_mask:
            self.res_man.save_soft_mask(self.curr_ti, self.curr_prob.cpu().numpy())
        self.gui.set_canvas(self.vis_image)

    def show_current_frame(self, fast: bool = False, invalid_soft_mask: bool = False):
        # Re-compute overlay and show the image
        if fast:
            self.update_current_image_fast(invalid_soft_mask)
        else:
            self.compose_current_im()
            if self.save_visualization_mode == 'Always':
                self.res_man.save_visualization(self.curr_ti, self.vis_mode, self.vis_image)
            self.update_canvas()

        self.gui.update_slider(self.curr_ti)
        self.gui.frame_name.setText(self.res_man.names[self.curr_ti] + '.jpg')

    def set_vis_mode(self):
        event_old = getattr(self, 'vis_mode', None)
        self.vis_mode = self.gui.combo.currentText()
        self._log(lambda: self._setting_changed('vis_mode', event_old, self.vis_mode, VisChanged))
        self.show_current_frame()

    def save_current_mask(self):
        # save mask to hard disk
        self.res_man.save_mask(self.curr_ti, self.curr_mask)

    def on_slider_update(self):
        # a stroke still open when the frame changes ends here, on the old frame's mask
        if self._event_stroke is not None:
            self._log(lambda: self._close_brush_stroke('frame_change'))
        # 1. Captura para onde o slider foi movido
        target_ti = self.gui.tl_slider.value()

        if not self.propagating:
            self._log(lambda: self._frame_changed(target_ti))
            # --- MODO EDIÇÃO / PLAYBACK ---
            
            # A. SALVAR O PASSADO: 
            # Verifica se o frame ANTIGO (self.curr_ti atual) precisa ser salvo.
            # Como ainda não atualizamos self.curr_ti, isso salva no arquivo correto (o anterior).
            if self.curr_frame_dirty:
                self.save_current_mask()
            
            self.curr_frame_dirty = False

            if hasattr(self.click_ctrl, 'reset_context'):
                self.click_ctrl.reset_context()

            self.reset_this_interaction(cause='frame_change')
            
            self.curr_ti = target_ti
            
            self.load_current_image_mask()
            self.show_current_frame()

        else:
            self.curr_ti = target_ti

    def on_jump_to_frame(self):
        if self.propagating:
            return
        
        current_text = self.gui.lcd.text()
        
        try:
            target_frame_str = current_text.split('/')[0].strip()
            target_frame = int(target_frame_str)

            if 0 <= target_frame < self.length:
                self._set_frame_via('jump', target_frame)
            else:
                self.gui.text(f"Invalid frame: {target_frame}. Must be between 0 and {self.length - 1}.")
                self.gui.lcd.blockSignals(True)
                self.gui.lcd.setText(f'{self.curr_ti} / {self.length - 1}')
                self.gui.lcd.blockSignals(False)

        except ValueError:
            self.gui.text(f"Invalid input: '{current_text}' is not a number.")
            self.gui.lcd.blockSignals(True)
            self.gui.lcd.setText(f'{self.curr_ti} / {self.length - 1}')
            self.gui.lcd.blockSignals(False)

    def on_forward_propagation(self):
        if self.propagating:
            # acts as a pause button
            self._log(lambda: self._propagation_pause_requested('on_forward_propagation'))
            self.propagating = False
            self.propagate_direction = 'none'
        else:
            self.propagate_fn = self.on_next_frame
            self.gui.forward_propagation_start()
            self.propagate_direction = 'forward'
            self._event_trigger = 'forward'
            self.on_propagate()

    def on_backward_propagation(self):
        if self.propagating:
            # acts as a pause button
            self._log(lambda: self._propagation_pause_requested('on_backward_propagation'))
            self.propagating = False
            self.propagate_direction = 'none'
        else:
            self.propagate_fn = self.on_prev_frame
            self.gui.backward_propagation_start()
            self.propagate_direction = 'backward'
            self._event_trigger = 'backward'
            self.on_propagate()

    def on_propagate_forward_selected(self):
        if self.propagating:
            self._log(lambda: self._propagation_pause_requested('on_propagate_forward_selected'))
            self.propagating = False
            self.propagate_direction = 'none'
            return

        if self.curr_object <= 0:
            self.gui.text('No object selected.')
            return

        if not np.any(self.curr_mask == self.curr_object):
            self.gui.text(f'Selected object {self.curr_object} has no mask in current frame.')
            return

        self.single_object_propagation = self.curr_object
        self.propagate_fn = self.on_next_frame
        self.gui.forward_propagation_start()
        self.propagate_direction = 'forward'
        self.gui.text(f'Propagating object {self.curr_object} forward from t={self.curr_ti}.')
        self._event_trigger = 'forward_selected'
        self.on_propagate()

    def on_pause(self):
        self.propagating = False
        self.single_object_propagation = None
        self.gui.text(f'Propagation stopped at t={self.curr_ti}.')
        self.gui.pause_propagation()
    
    def on_propagate(self):
        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            self.convert_current_image_mask_torch()

            # *** DEBUG LOG 1 ***
            print(f"\n=== DEBUG: Início on_propagate ===")
            print(f"curr_ti: {self.curr_ti}")
            print(f"num_objects (self): {self.num_objects}")
            print(f"num_objects (cfg): {self.cfg['num_objects']}")
            print(f"curr_prob.shape: {self.curr_prob.shape if self.curr_prob is not None else 'None'}")
            print(f"curr_mask unique values: {np.unique(self.curr_mask)}")
            
            self.gui.text(f'Propagation started at t={self.curr_ti}.')
            
            # --- Gerenciamento Inteligente de Memória ---
            if not hasattr(self, '_last_propagation_num_objects'):
                self._last_propagation_num_objects = self.num_objects
            event_flags = self._log_capture(self._propagation_flags)
            
            # Sempre limpa no frame 0 (início do vídeo)
            if self.curr_ti == 0:
                print(f"DEBUG: Limpando memória sensorial (frame 0)")
                self.processor.clear_sensory_memory()
            # ------------------------------------------------------

            # 1. Limpeza de Fantasmas
            self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
            self.curr_prob = index_numpy_to_one_hot_torch(self.curr_mask, self.num_objects + 1).to(
                self.device, non_blocking=True)

            # *** DEBUG LOG 2 ***
            print(f"DEBUG: Após limpeza de fantasmas")
            print(f"curr_prob.shape: {self.curr_prob.shape}")
            print(f"curr_mask unique values: {np.unique(self.curr_mask)}")

            print(f"DEBUG: Chamando processor.update_config() com num_objects={self.cfg['num_objects']}")
            self.processor.update_config(self.cfg)
            
            # Reinicializa o processador se o num_objects mudou
            if hasattr(self, '_last_propagation_num_objects'):
                if (self.active_propagator == 'Cutie'
                        and self._last_propagation_num_objects != self.num_objects):
                    print(f"DEBUG: Recriando InferenceCore para suportar {self.num_objects} objetos")
                    self.processor = InferenceCore(self.cutie, self.cfg)
                    print(f"DEBUG: InferenceCore recriado com sucesso")
            
            # 2. Inicialização / Reinserção
            print(f"DEBUG: Chamando processor.step() com force_permanent=True")
            
            idx_mask_np = torch_prob_to_numpy_mask(self.curr_prob)
            idx_mask_torch = torch.from_numpy(idx_mask_np).to(self.device, dtype=torch.long)
            
            all_object_ids = list(range(1, self.num_objects + 1))
            
            # --- FIX 1: Criação da LUT (LookUp Table) O(1) ANTES do step inicial ---
            self.active_prop_objects = torch.unique(idx_mask_torch).to(torch.long)
            self.is_active_lut = torch.zeros(self.num_objects + 1, dtype=torch.bool, device=self.device)
            self.is_active_lut[self.active_prop_objects] = True
            self._log(lambda: self._propagation_started(event_flags))
            
            print(f"DEBUG: idx_mask unique values: {torch.unique(idx_mask_torch)}")
            print(f"DEBUG: Passando object_ids: {all_object_ids}")
            
            self.curr_prob = self.processor.step(
                self.curr_image_torch,
                idx_mask_torch,
                objects=all_object_ids,
                idx_mask=True,
                force_permanent=True
            )
            self._log(lambda: self._reference_committed(
                self._event_run['perm_before'], self._event_run['active'], implicit=True))
            
            print(f"DEBUG: Após primeiro step(), curr_prob.shape = {self.curr_prob.shape}")
            
            self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
            
            self.interacted_prob = None
            self.reset_this_interaction(cause='propagation')
            self.show_current_frame(fast=True, invalid_soft_mask=True)

            self.propagating = True
            self.gui.clear_all_mem_button.setEnabled(False)
            self.gui.clear_non_perm_mem_button.setEnabled(False)
            self.gui.tl_slider.setEnabled(False)

            dataset = PropagationReader(self.res_man, self.curr_ti, self.propagate_direction)
            loader = get_data_loader(dataset, self.cfg.num_read_workers)

            # --- LOOP DE PROPAGAÇÃO ---
            frame_count = 0
            event_exit = 'loader_exhausted'
            for data in loader:
                if not self.propagating:
                    break
                
                frame_count += 1
                event_t0 = self._log_capture(time.perf_counter)
                self.curr_image_np, self.curr_image_torch = data
                self.curr_image_torch = self.curr_image_torch.to(self.device, non_blocking=True)
                self.propagate_fn()

                # *** DEBUG LOG 4 ***
                print(f"\n--- DEBUG: Frame {self.curr_ti} (iteração {frame_count}) ---")
                print(f"curr_prob.shape antes do step: {self.curr_prob.shape}")

                # O propagador ativo (Cutie ou SAM 3) processa o frame (a única passada pela rede neural no loop)
                try:
                    self.curr_prob = self.processor.step(self.curr_image_torch)
                except SamServerError as exc:  # this frame keeps the mask it had on disk
                    self.gui.text(f'Propagation stopped at t={self.curr_ti}: {exc}')
                    event_exit = 'propagator_error'
                    break
                
                print(f"curr_prob.shape após step: {self.curr_prob.shape}")

                # ==========================================================
                # 2. IMPOSIÇÃO DA RESTRIÇÃO GEOMÉTRICA (POLYLINE — PROPAGAÇÃO)
                # Aplica a barreira de TODOS os objetos que possuem cerca ativa,
                # respeitando o isolamento: cada barreira só afeta seu próprio canal.
                # Simetria garantida: funciona em forward E backward.
                # ==========================================================
                for obj_id in list(self.negative_anchors.keys()):
                    if obj_id < self.curr_prob.shape[0]:
                        self.curr_prob = self._apply_polyline_barrier(
                            self.curr_prob,
                            obj_id=obj_id,
                            frame_idx=self.curr_ti
                        )
                # ==========================================================

                # --- MASK PRESERVATION ---
                print(f"DEBUG MASK: single_object_propagation={self.single_object_propagation}")
                if self.single_object_propagation is not None:
                    # Single-object mode: keep only the selected object's channel from CUTIE
                    sel_id = self.single_object_propagation
                    propagated_channel = self.curr_prob[sel_id].clone()
                    print(f"DEBUG MASK: sel_id={sel_id}, propagated_channel max={propagated_channel.max():.4f}, nonzero={(propagated_channel > 0.5).sum().item()}")

                    # Load existing mask from disk
                    existing_mask_np = self.res_man.get_mask(self.curr_ti)

                    if existing_mask_np is not None:
                        # Rebuild curr_prob from disk mask (preserves all other objects)
                        existing_mask_t = torch.from_numpy(existing_mask_np).to(self.device, dtype=torch.long)
                        self.curr_prob = torch.nn.functional.one_hot(
                            existing_mask_t, num_classes=self.num_objects + 1
                        ).permute(2, 0, 1).float()

                        # Collision protection: zero out pixels where other objects exist
                        other_objects_mask = (existing_mask_t > 0) & (existing_mask_t != sel_id)
                        propagated_channel[other_objects_mask] = 0.0
                    else:
                        # No existing mask: start from empty (background only)
                        self.curr_prob = torch.zeros(
                            (self.num_objects + 1, self.h, self.w),
                            dtype=torch.float, device=self.device
                        )
                        self.curr_prob[0] = 1.0  # background

                    # Overwrite only the selected object's channel
                    self.curr_prob[sel_id] = propagated_channel
                    sel_pixels = propagated_channel > 0.5
                    self.curr_prob[0][sel_pixels] = 0.0

                else:
                    # Normal multi-object mode: existing preservation logic
                    propagated_mask_raw = torch.argmax(self.curr_prob, dim=0)
                    print(f"DEBUG MASK: normal mode, argmax unique: {torch.unique(propagated_mask_raw).cpu().numpy()}")
                    existing_mask_np = self.res_man.get_mask(self.curr_ti)
                    if existing_mask_np is not None:
                        existing_mask_t = torch.from_numpy(existing_mask_np).to(self.device, dtype=torch.long)
                        propagated_mask_t = torch.argmax(self.curr_prob, dim=0)
                        final_mask_t = propagated_mask_t.clone()

                        is_active_mask = self.is_active_lut[existing_mask_t]

                        untracked_mask = (existing_mask_t > 0) & (~is_active_mask)
                        final_mask_t[untracked_mask] = existing_mask_t[untracked_mask]

                        conflict_mask = (existing_mask_t > 0) & (final_mask_t > 0) & (existing_mask_t != final_mask_t)
                        final_mask_t[conflict_mask] = existing_mask_t[conflict_mask]

                        if untracked_mask.any() or conflict_mask.any():
                            self.curr_prob = torch.nn.functional.one_hot(
                                final_mask_t, num_classes=self.num_objects + 1
                            ).permute(2, 0, 1).float()

                # Mantém o array numpy atualizado para as funções de visualização da UI
                self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
                print(f"DEBUG MASK: curr_mask unique after preservation: {np.unique(self.curr_mask)}")

                # --- FISCAL YOLO (disabled during single-object propagation) ---
                yolo_candidates = self.yolo_data.get(self.curr_ti, []) if self.single_object_propagation is None else []
                stop_propagation = False
                if yolo_candidates:
                    high_conf_candidates = [c for c in yolo_candidates if c['confidence'] > 0.8]
                    print(f"DEBUG: {len(high_conf_candidates)} candidatos YOLO com confiança > 0.8")
                    
                    for det in high_conf_candidates:
                        bbox = det['bbox_xyxy']
                        if self.is_box_empty_in_mask(bbox, self.curr_mask):
                            class_name = det.get('class_name', 'Unknown')
                            self.gui.text(f"ALERT: New object detected: {class_name}")
                            
                            # Ação Automática SAM
                            next_obj_id = self.num_objects + 1
                            
                            print(f"DEBUG: Tentando adicionar objeto {next_obj_id}")
                            print(f"DEBUG: curr_prob.shape ANTES de expansão: {self.curr_prob.shape}")
                            
                            # Chama API
                            mask_tensor = self.sam_ctrl.predict_bbox(
                                self.curr_image_np, bbox, frame_idx=self.curr_ti, obj_id=next_obj_id
                            )
                            
                            if mask_tensor is not None:
                                print(f"DEBUG: Máscara SAM recebida, shape: {mask_tensor.shape}")
                                
                                # Expande curr_prob ANTES
                                old_prob = self.curr_prob
                                new_shape = (next_obj_id + 1, self.h, self.w)
                                print(f"DEBUG: Expandindo curr_prob de {old_prob.shape} para {new_shape}")
                                
                                self.curr_prob = torch.zeros(new_shape, dtype=old_prob.dtype, device=self.device)
                                self.curr_prob[:old_prob.shape[0]] = old_prob
                                
                                print(f"DEBUG: curr_prob.shape APÓS expansão: {self.curr_prob.shape}")
                                
                                # Atualiza metadados
                                self.on_add_object(origin='auto')
                                
                                # Proteger os objetos durante a auto-adição YOLO na propagação
                                other_objs_mask = torch.zeros_like(mask_tensor, dtype=torch.bool).squeeze()
                                # Verifica todos os canais existentes, exceto o background (0) e o recém-criado
                                for i in range(1, self.curr_prob.shape[0] - 1): 
                                    other_objs_mask |= (self.curr_prob[i].squeeze() > 0.5)
                                    
                                safe_mask_tensor = mask_tensor.clone().squeeze()
                                safe_mask_tensor[other_objs_mask] = 0.0
                                
                                print(f"DEBUG: Atribuindo máscara ao canal {next_obj_id}")
                                self.curr_prob[next_obj_id] = safe_mask_tensor
                                
                                print(f"DEBUG: Chamando aggregate_wbg")
                                self.curr_prob = aggregate_wbg(self.curr_prob[1:], keep_bg=True, hard=True)
                                
                                print(f"DEBUG: curr_prob.shape após aggregate: {self.curr_prob.shape}")
                                
                                self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
                                self.object_labels[next_obj_id] = class_name
                                self.save_labels()
                                self._log(lambda: self._deprecated(
                                    'yolo', 'auto_add', self.curr_ti, next_obj_id, source='auto'))
                                
                                print(f"DEBUG: Objeto {next_obj_id} adicionado com sucesso")
                                print(f"DEBUG: num_objects atualizado para {self.num_objects}")
                                
                                stop_propagation = True
                                break
                # -------------------

                self._log(lambda: self._propagation_frame_record(
                    frame_count, existing_mask_np,
                    *((untracked_mask.sum(), conflict_mask.sum())
                      if self.single_object_propagation is None and existing_mask_np is not None
                      else (0, 0)),
                    event_t0))
                self.save_current_mask()
                self.show_current_frame(fast=True)
                self.update_memory_gauges()
                self.gui.process_events()

                if stop_propagation:
                    self.propagating = False
                    self.gui.text(f"Paused for new object {self.num_objects}.")
                    self.hit_number_key(self.num_objects, origin='auto')
                    print(f"DEBUG: Propagação pausada no frame {self.curr_ti}")
                    event_exit = 'yolo_new_object'
                    break

                if self.curr_ti == 0 or self.curr_ti == self.T - 1:
                    print(f"DEBUG: Fim do vídeo alcançado (curr_ti={self.curr_ti})")
                    event_exit = 'video_boundary'
                    break

            self._log(lambda: self._propagation_ended(frame_count, event_exit))
            if self.active_propagator in SAM_MODELS:
                self.processor.end_run()
            print(f"=== DEBUG: Fim on_propagate ===\n")

            if self.single_object_propagation is not None:
                self.gui.text(f'Single-object propagation completed at t={self.curr_ti}.')

            # Atualiza o rastreamento para próxima propagação
            self._last_propagation_num_objects = self.num_objects
            self.single_object_propagation = None
            self.propagating = False
            self.curr_frame_dirty = False
            self.on_pause()
            self.on_slider_update()
            self.gui.process_events()

    '''
    def on_propagate(self):
        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            self.convert_current_image_mask_torch()

            # *** DEBUG LOG 1 ***
            print(f"\n=== DEBUG: Início on_propagate ===")
            print(f"curr_ti: {self.curr_ti}")
            print(f"num_objects (self): {self.num_objects}")
            print(f"num_objects (cfg): {self.cfg['num_objects']}")
            print(f"curr_prob.shape: {self.curr_prob.shape if self.curr_prob is not None else 'None'}")
            print(f"curr_mask unique values: {np.unique(self.curr_mask)}")
            
            self.gui.text(f'Propagation started at t={self.curr_ti}.')
            
            # --- CORREÇÃO: Gerenciamento Inteligente de Memória ---
            # Detecta se houve mudança no número de objetos desde a última propagação
            # Registra o estado atual para próxima comparação
            if not hasattr(self, '_last_propagation_num_objects'):
                self._last_propagation_num_objects = self.num_objects
            
            # Sempre limpa no frame 0 (início do vídeo)
            if self.curr_ti == 0:
                print(f"DEBUG: Limpando memória sensorial (frame 0)")
                self.processor.clear_sensory_memory()
            # ------------------------------------------------------

            # 1. Limpeza de Fantasmas (Mantido)
            self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
            self.curr_prob = index_numpy_to_one_hot_torch(self.curr_mask, self.num_objects + 1).to(
                self.device, non_blocking=True)

            # *** DEBUG LOG 2 ***
            print(f"DEBUG: Após limpeza de fantasmas")
            print(f"curr_prob.shape: {self.curr_prob.shape}")
            print(f"curr_mask unique values: {np.unique(self.curr_mask)}")

            # *** CORREÇÃO: Atualiza a configuração do processador ***
            print(f"DEBUG: Chamando processor.update_config() com num_objects={self.cfg['num_objects']}")
            self.processor.update_config(self.cfg)
            
            # *** CORREÇÃO CRÍTICA: Reinicializa o processador se o num_objects mudou ***
            # O update_config não é suficiente - precisamos recriar a instância
            if hasattr(self, '_last_propagation_num_objects'):
                if self._last_propagation_num_objects != self.num_objects:
                    print(f"DEBUG: Recriando InferenceCore para suportar {self.num_objects} objetos")
                    # Mantém a referência ao modelo Cutie, mas recria o processador
                    self.processor = InferenceCore(self.cutie, self.cfg)
                    print(f"DEBUG: InferenceCore recriado com sucesso")
            
            # *** DEBUG LOG 3: Verificar estado interno do processador ***
            try:
                if hasattr(self.processor, 'num_objects'):
                    print(f"DEBUG: processor.num_objects = {self.processor.num_objects}")
                if hasattr(self.processor.memory, 'num_objects'):
                    print(f"DEBUG: processor.memory.num_objects = {self.processor.memory.num_objects}")
            except Exception as e:
                print(f"DEBUG: Erro ao verificar processor state: {e}")

            # 2. Inicialização / Reinserção
            print(f"DEBUG: Chamando processor.step() com force_permanent=True")
            
            # *** CORREÇÃO DEFINITIVA: Converter para formato idx_mask ***
            # O problema: quando passamos curr_prob[1:] (4 canais), o código em inference_core
            # linha 280 faz mask[tmp_id] onde tmp_id vai de 1-4, mas mask tem índices 0-3
            # Solução: Converter probabilidades para máscara de índices antes de passar
            idx_mask_np = torch_prob_to_numpy_mask(self.curr_prob)
            idx_mask_torch = torch.from_numpy(idx_mask_np).to(self.device, dtype=torch.long)
            
            all_object_ids = list(range(1, self.num_objects + 1))
            
            # --- FIX 1: Criação da LUT (LookUp Table) O(1) ANTES do step inicial ---
            self.active_prop_objects = torch.unique(idx_mask_torch).to(torch.long)
            self.is_active_lut = torch.zeros(self.num_objects + 1, dtype=torch.bool, device=self.device)
            self.is_active_lut[self.active_prop_objects] = True
            
            self.curr_prob = self.processor.step(
                self.curr_image_torch,
                idx_mask_torch,
                objects=all_object_ids,
                idx_mask=True,
                force_permanent=True
            )
            
            print(f"DEBUG: Após primeiro step(), curr_prob.shape = {self.curr_prob.shape}")
            
            self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
            
            self.interacted_prob = None
            self.reset_this_interaction()
            self.show_current_frame(fast=True, invalid_soft_mask=True)

            self.propagating = True
            self.gui.clear_all_mem_button.setEnabled(False)
            self.gui.clear_non_perm_mem_button.setEnabled(False)
            self.gui.tl_slider.setEnabled(False)

            dataset = PropagationReader(self.res_man, self.curr_ti, self.propagate_direction)
            loader = get_data_loader(dataset, self.cfg.num_read_workers)

            # --- LOOP DE PROPAGAÇÃO ---
            frame_count = 0
            for data in loader:
                if not self.propagating:
                    break
                
                frame_count += 1
                self.curr_image_np, self.curr_image_torch = data
                self.curr_image_torch = self.curr_image_torch.to(self.device, non_blocking=True)
                self.propagate_fn()

                # *** DEBUG LOG 4 ***
                print(f"\n--- DEBUG: Frame {self.curr_ti} (iteração {frame_count}) ---")
                print(f"curr_prob.shape antes do step: {self.curr_prob.shape}")

                # Cutie Propaga
                self.curr_prob = self.processor.step(self.curr_image_torch)
                
                print(f"curr_prob.shape após step: {self.curr_prob.shape}")
                
                existing_mask_np = self.res_man.get_mask(self.curr_ti)
                if existing_mask_np is not None:
                    existing_mask_t = torch.from_numpy(existing_mask_np).to(self.device, dtype=torch.long)
                    propagated_mask_t = torch.max(self.curr_prob, dim=0).indices
                    
                    final_mask_t = propagated_mask_t.clone()
                    
                    # 1. Restaurar objetos do futuro (ex: marcados no frame 50) que não estão na propagação atual
                    # (Se o objeto estava no frame, mas não estava no frame inicial 25, nós o resgatamos)
                    untracked_mask = (existing_mask_t > 0) & (~torch.isin(existing_mask_t, self.active_prop_objects))
                    final_mask_t[untracked_mask] = existing_mask_t[untracked_mask]
                    
                    # 2. Impedir que a propagação sobrescreva pixels de outros objetos já consolidados na tela
                    conflict_mask = (existing_mask_t > 0) & (final_mask_t > 0) & (existing_mask_t != final_mask_t)
                    final_mask_t[conflict_mask] = existing_mask_t[conflict_mask]
                    
                    # Se salvamos algum pixel, atualizamos a memória do Cutie para ele aprender essa correção
                    if untracked_mask.any() or conflict_mask.any():
                        self.curr_prob = index_numpy_to_one_hot_torch(final_mask_t.cpu().numpy(), self.num_objects + 1).to(self.device)
                        self.processor.step(
                            self.curr_image_torch,
                            final_mask_t,
                            objects=all_object_ids,
                            idx_mask=True,
                            force_permanent=True
                        )
                # --- FIM DA CORREÇÃO ---

                self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)

                # --- FISCAL YOLO ---
                yolo_candidates = self.yolo_data.get(self.curr_ti, [])
                stop_propagation = False
                if yolo_candidates:
                    high_conf_candidates = [c for c in yolo_candidates if c['confidence'] > 0.8]
                    print(f"DEBUG: {len(high_conf_candidates)} candidatos YOLO com confiança > 0.8")
                    
                    for det in high_conf_candidates:
                        bbox = det['bbox_xyxy']
                        if self.is_box_empty_in_mask(bbox, self.curr_mask):
                            class_name = det.get('class_name', 'Unknown')
                            self.gui.text(f"ALERT: New object detected: {class_name}")
                            
                            # Ação Automática SAM
                            next_obj_id = self.num_objects + 1
                            
                            print(f"DEBUG: Tentando adicionar objeto {next_obj_id}")
                            print(f"DEBUG: curr_prob.shape ANTES de expansão: {self.curr_prob.shape}")
                            
                            # Chama API
                            mask_tensor = self.sam_ctrl.predict_bbox(
                                self.curr_image_np, bbox, frame_idx=self.curr_ti, obj_id=next_obj_id
                            )
                            
                            if mask_tensor is not None:
                                print(f"DEBUG: Máscara SAM recebida, shape: {mask_tensor.shape}")
                                
                                # *** CORREÇÃO: Expande curr_prob ANTES ***
                                old_prob = self.curr_prob
                                new_shape = (next_obj_id + 1, self.h, self.w)
                                print(f"DEBUG: Expandindo curr_prob de {old_prob.shape} para {new_shape}")
                                
                                self.curr_prob = torch.zeros(new_shape, dtype=old_prob.dtype, device=self.device)
                                self.curr_prob[:old_prob.shape[0]] = old_prob
                                
                                print(f"DEBUG: curr_prob.shape APÓS expansão: {self.curr_prob.shape}")
                                
                                # Atualiza metadados
                                self.on_add_object()
                                
                                print(f"DEBUG: Atribuindo máscara ao canal {next_obj_id}")
                                self.curr_prob[next_obj_id] = mask_tensor
                                
                                print(f"DEBUG: Chamando aggregate_wbg")
                                self.curr_prob = aggregate_wbg(self.curr_prob[1:], keep_bg=True, hard=True)
                                
                                print(f"DEBUG: curr_prob.shape após aggregate: {self.curr_prob.shape}")
                                
                                self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
                                self.object_labels[next_obj_id] = class_name
                                self.save_labels()
                                
                                print(f"DEBUG: Objeto {next_obj_id} adicionado com sucesso")
                                print(f"DEBUG: num_objects atualizado para {self.num_objects}")
                                
                                stop_propagation = True
                                break
                # -------------------

                self.save_current_mask()
                self.show_current_frame(fast=True)
                self.update_memory_gauges()
                self.gui.process_events()

                if stop_propagation:
                    self.propagating = False
                    self.gui.text(f"Paused for new object {self.num_objects}.")
                    self.hit_number_key(self.num_objects)
                    print(f"DEBUG: Propagação pausada no frame {self.curr_ti}")
                    break

                if self.curr_ti == 0 or self.curr_ti == self.T - 1:
                    print(f"DEBUG: Fim do vídeo alcançado (curr_ti={self.curr_ti})")
                    break

            print(f"=== DEBUG: Fim on_propagate ===\n")
            
            # Atualiza o rastreamento para próxima propagação
            self._last_propagation_num_objects = self.num_objects
            
            self.propagating = False
            self.curr_frame_dirty = False
            self.on_pause()
            self.on_slider_update()
            self.gui.process_events()
    '''

    def is_box_empty_in_mask(self, bbox, mask_np, threshold=0.1):
        """
        Verifica se a região da BBox está 'vazia' na máscara atual.
        Retorna True se a interseção for desprezível (objeto novo).
        """
        x1, y1, x2, y2 = [int(c) for c in bbox]
        
        # Garante limites da imagem
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(self.w, x2); y2 = min(self.h, y2)
        
        if x2 <= x1 or y2 <= y1: return False

        # Recorta a região da máscara correspondente à caixa
        mask_crop = mask_np[y1:y2, x1:x2]
        
        # Conta pixels que NÃO são fundo ( > 0 )
        occupied_pixels = np.count_nonzero(mask_crop)
        total_pixels = (x2 - x1) * (y2 - y1)
        
        occupancy_rate = occupied_pixels / total_pixels
        
        # Se menos de 10% (threshold) da caixa estiver ocupada, consideramos "vazia"
        return occupancy_rate < threshold

    def pause_propagation(self):
        self.propagating = False

    def on_commit(self):
        if self.interacted_prob is None:
            self.load_current_image_mask()
        else:
            self._log(lambda: self._end_click_session('commit'))
            self.complete_interaction()
            self.update_interacted_mask()

        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            self.convert_current_image_mask_torch()
            
            # Limpeza rápida antes de salvar memória permanente para evitar lixo
            self.curr_mask = torch_prob_to_numpy_mask(self.curr_prob)
            self.curr_prob = index_numpy_to_one_hot_torch(self.curr_mask, self.num_objects + 1).to(
                self.device, non_blocking=True)

            self.gui.text(f'Permanent memory saved at {self.curr_ti}.')
            event_commit = self._log_capture(
                lambda: (self._perm_tokens(), sorted(measure.areas(self.curr_mask))))
            
            self.curr_prob = self.processor.step(self.curr_image_torch,
                                                 self.curr_prob[1:], # <--- [1:] AQUI TAMBÉM
                                                 idx_mask=False,
                                                 force_permanent=True)
            self._log(lambda: self._reference_committed(*event_commit, implicit=False))
            self.update_memory_gauges()
            self.update_gpu_gauges()

    def on_play_video_timer(self):
        event_from = self.curr_ti  # curr_ti moves before the slider does
        self.curr_ti += 1
        if self.curr_ti > self.T - 1:
            self.curr_ti = 0
        self._set_frame_via('playback', self.curr_ti, event_from)

    def on_export_visualization(self):
        # NOTE: Save visualization at the end of propagation
        image_folder = path.join(self.cfg['workspace'], 'visualization', self.vis_mode)
        save_folder = self.cfg['workspace']
        if path.exists(image_folder):
            # Sorted so frames will be in order
            output_path = path.join(save_folder, f'visualization_{self.vis_mode}.mp4')
            self.gui.text(f'Exporting visualization -- please wait')
            self.gui.process_events()
            convert_frames_to_video(image_folder,
                                    output_path,
                                    fps=self.output_fps,
                                    bitrate=self.output_bitrate,
                                    progress_callback=self.gui.progressbar_update)
            self._log(lambda: self._emit(Export(
                kind='visualization_video', path=str(output_path),
                params={'vis_mode': str(self.vis_mode), 'fps': self.output_fps,
                        'bitrate': self.output_bitrate})))
            self.gui.text(f'Visualization exported to {output_path}')
            self.gui.progressbar_update(0)
        else:
            self.gui.text(f'No visualization images found in {image_folder}')

    def on_export_binary(self):
        # export masks in binary format for other applications, e.g., ProPainter
        mask_folder = path.join(self.cfg['workspace'], 'masks')
        save_folder = path.join(self.cfg['workspace'], 'binary_masks')
        if path.exists(mask_folder):
            os.makedirs(save_folder, exist_ok=True)
            self.gui.text(f'Exporting binary masks -- please wait')
            self.gui.process_events()
            convert_mask_to_binary(mask_folder,
                                   save_folder,
                                   self.vis_target_objects,
                                   progress_callback=self.gui.progressbar_update)
            self._log(lambda: self._emit(Export(
                kind='binary_masks', path=str(save_folder),
                params={'target_objects': [int(o) for o in self.vis_target_objects]})))
            self.gui.text(f'Binary masks exported to {save_folder}')
            self.gui.progressbar_update(0)
        else:
            self.gui.text(f'No masks found in {mask_folder}')

    def on_object_dial_change(self):
        object_id = self.gui.object_dial.value()
        self.hit_number_key(object_id, origin='dial')

    def on_fps_dial_change(self):
        event_old = getattr(self, 'output_fps', None)
        self.output_fps = self.gui.fps_dial.value()
        self._log(lambda: self._setting_changed('output_fps', event_old, self.output_fps))

    def on_bitrate_dial_change(self):
        event_old = getattr(self, 'output_bitrate', None)
        self.output_bitrate = self.gui.bitrate_dial.value()
        self._log(lambda: self._setting_changed('output_bitrate', event_old, self.output_bitrate))

    def on_add_object(self, *, origin: str = 'user'):
        # origin ('user' | 'auto' for YOLO flows) is keyword-only so clicked(bool) cannot land in it
        self.reset_this_interaction(cause='add_object') # Clear pending clicks

        if hasattr(self.click_ctrl, 'reset_context'):
            self.click_ctrl.reset_context()

        self.num_objects += 1
        self.cfg['num_objects'] = self.num_objects # Update config
        self.gui.object_dial.setMaximum(self.num_objects) # Update UI
        self.res_man.add_object_directory(self.num_objects) # Create dir
        if origin == 'user':  # YOLO-added objects are logged as deprecated_feature_used
            self._log(lambda: self._emit(ObjectAdded(obj=int(self.num_objects))))

        # Resize probability tensor
        if self.curr_prob is not None:
            old_prob = self.curr_prob
            new_shape = (self.num_objects + 1, self.h, self.w)
            self.curr_prob = torch.zeros(new_shape, dtype=old_prob.dtype, device=self.device)
            self.curr_prob[:old_prob.shape[0]] = old_prob
        else:
            # It's None, it will be created with the correct size 
            # by convert_current_image_mask_torch when needed.
            pass

        self.gui.text(f"Added new object. Total objects: {self.num_objects}")
        self.hit_number_key(self.num_objects, origin='auto') # Switch to it

    def on_label_changed(self):
        event_before = self._log_capture(lambda: self._attribute_before(self.object_labels))
        new_label = self.gui.object_label_edit.text()
        if not new_label.strip():
            if self.curr_object in self.object_labels:
                del self.object_labels[self.curr_object]
                self.gui.text(f"Removed label for object {self.curr_object}")
        else:
            self.object_labels[self.curr_object] = new_label
            self.gui.text(f"Set label for object {self.curr_object} to: {new_label}")
        self._log(lambda: self._attribute_changed('label', self.object_labels, event_before))
        self.save_labels()

    def update_interacted_mask(self):
        self.curr_prob = self.interacted_prob
        self.curr_mask = torch_prob_to_numpy_mask(self.interacted_prob)
        self.save_current_mask()
        self.show_current_frame()
        self.curr_frame_dirty = False

    def reset_this_interaction(self, cause: str = 'other'):
        self._log(lambda: self._end_click_session(cause))
        self.complete_interaction()
        self.interacted_prob = None
        if self.click_ctrl is not None:
            self.click_ctrl.unanchor()

    def on_reset_mask(self):
        event_before = self._log_capture(self._clear_before)
        self.curr_mask.fill(0)
        if self.curr_prob is not None:
            self.curr_prob.fill_(0)
        self.curr_frame_dirty = True
        self.save_current_mask()
        if event_before is not None:
            self._log(lambda: self._emit(FrameCleared(**event_before)))
        self.reset_this_interaction(cause='reset_mask')
        self.show_current_frame()

    def on_reset_object(self):
        event_before = self._log_capture(self._curr_object_snapshot)  # obj, frame, area_before
        self.curr_mask[self.curr_mask == self.curr_object] = 0
        if self.curr_prob is not None:
            self.curr_prob[self.curr_object] = 0
        self.curr_frame_dirty = True
        self.save_current_mask()
        if event_before is not None:
            self._log(lambda: self._emit(ObjectFrameCleared(
                obj=event_before['obj'], frame=event_before['frame'],
                px_removed=event_before['area_before'])))
        self.reset_this_interaction(cause='reset_object')
        self.show_current_frame()

    def on_remove_object_all_frames(self):
        if self.propagating:
            self.gui.text("Cannot remove object while propagating.")
            return

        object_id = self.curr_object
        if object_id == 0:
            self.gui.text("Cannot remove background (object 0).")
            return

        reply = QMessageBox.question(self.gui, 'Confirm Permanent Removal',
                                     f"Are you sure you want to permanently remove object {object_id} from all {self.length} frames?\n\nThis will delete all masks for this object from disk and cannot be undone.",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)

        if reply != QMessageBox.StandardButton.Yes:
            self._log(lambda: self._object_removal_cancelled(object_id, 'controller_dialog'))
            self.gui.text(f"Removal of object {object_id} cancelled.")
            return
        event_before = self._log_capture(lambda: self._removal_before(object_id))
        event_saved = []  # frames already written without the object
        event_logged = False

        self.gui.text(f"Removing object {object_id} from all frames. Please wait...")
        self.gui.process_events()

        try:
            # 1. Preparar pasta de backup temporária
            backup_root = path.join(self.cfg['workspace'], 'undo_cache')
            os.makedirs(backup_root, exist_ok=True)
            
            # Limpa backup anterior (só suportamos 1 nível de undo para essa operação pesada por enquanto)
            if self.last_deleted_info is not None:
                shutil.rmtree(self.last_deleted_info['backup_dir'], ignore_errors=True)

            current_backup_dir = path.join(backup_root, f'obj_{object_id}')
            os.makedirs(current_backup_dir, exist_ok=True)
            os.makedirs(path.join(current_backup_dir, 'masks'), exist_ok=True)

            frames_affected = []

            # 2. Backup e Remoção do Soft Mask (Pasta)
            soft_mask_dir_obj = path.join(self.res_man.soft_mask_dir, f'{object_id}')
            soft_mask_backup_dest = path.join(current_backup_dir, 'soft_masks')
            
            has_soft_mask = path.exists(soft_mask_dir_obj)
            if has_soft_mask:
                # Movemos em vez de deletar (muito mais rápido e serve como backup)
                shutil.move(soft_mask_dir_obj, soft_mask_backup_dest)
                # Recriamos a pasta vazia para não quebrar o resto do código
                self.res_man.add_object_directory(object_id)

            # 3. Backup e Modificação das Máscaras (Hard Masks)
            for ti in range(self.length):
                mask = self.res_man.get_mask(ti)
                if mask is not None:
                    if np.any(mask == object_id):
                        # Salva cópia do original ANTES de alterar
                        frames_affected.append(ti)
                        mask_name = self.res_man.names[ti]
                        original_mask_path = path.join(self.res_man.mask_dir, mask_name + '.png')
                        backup_mask_path = path.join(current_backup_dir, 'masks', mask_name + '.png')
                        shutil.copy2(original_mask_path, backup_mask_path)
                        if event_before is not None:
                            event_before['px_by_frame'][ti] = self._log_capture(
                                lambda: int(np.count_nonzero(mask == object_id)))

                        # Altera o atual (remove o objeto)
                        mask[mask == object_id] = 0
                        self.res_man.save_mask(ti, mask)
                        if event_before is not None:
                            event_saved.append(ti)
                
                if ti % 20 == 0:
                    self.gui.progressbar_update((ti + 1) / self.length)
                    self.gui.process_events()

            # 4. Salvar Metadados do Undo
            self.last_deleted_info = {
                'id': object_id,
                'label': self.object_labels.get(object_id, ""),
                'model': self.object_models.get(object_id, ""),
                'size': self.object_sizes.get(object_id, ""),
                'backup_dir': current_backup_dir,
                'has_soft_mask': has_soft_mask,
                'frames_affected': frames_affected
            }

            # 5. Remoção de Label e Atualização UI
            if object_id in self.object_labels:
                del self.object_labels[object_id]
                self.save_labels()
                if object_id == self.curr_object:
                    self.gui.update_object_label("")

            if object_id in self.object_models: 
                del self.object_models[object_id]
                self.save_models()

            if object_id in self.object_sizes:
                del self.object_sizes[object_id]
                self.save_sizes()

            if object_id in self.object_clicks:
                del self.object_clicks[object_id]
                self.save_clicks()
            self._log(lambda: self._object_removed(object_id, frames_affected, event_before))
            event_logged = True

            self.gui.progressbar_update(0)
            self.gui.text(f"Object {object_id} removed. Press Ctrl+Z to Undo.")
            self.load_current_image_mask()
            self.show_current_frame()

        except Exception as e:
            self.gui.text(f"Error removing object: {e}")
            log.error(f"Failed to remove object {object_id}: {e}")
            if not event_logged:
                self._log(lambda: self._object_removed(object_id, event_saved, event_before,
                                                       failed=True))
            self.gui.progressbar_update(0)
    
    def on_clear_polyline(self, obj_id: int | None = None) -> None:
        """
        Limpa todos os vértices da cerca de contenção de um objeto.
        Se obj_id for None, usa o objeto atualmente ativo.
        """
        target = obj_id if obj_id is not None else self.curr_object

        cleared_anchors = self.negative_anchors.pop(target, [])

        n = len(cleared_anchors)
        self._log(lambda: self._emit(PolylineCleared(
            obj=int(target), n_vertices=n, frames=sorted({int(t) for (t, _, _) in cleared_anchors}))))
        self.gui.text(f"Polyline of Obj {target} cleared ({n} vertex(es) removed).")
        self.gui.main_canvas.update()
        self.save_polylines()

    def on_undo_delete(self):
        if self.last_deleted_info is None:
            self._log(lambda: self._undo_logged('nothing_to_undo', None))
            self.gui.text("Nothing to undo.")
            return

        info = self.last_deleted_info
        obj_id = info['id']
        backup_dir = info['backup_dir']

        self.gui.text(f"Undoing deletion of Object {obj_id}...")
        self.gui.process_events()
        event_restored = 0  # frames restored before a failure

        try:
            # 1. Restaurar Soft Masks
            if info['has_soft_mask']:
                # Remove a pasta vazia/nova que foi criada na deleção
                current_soft_dir = path.join(self.res_man.soft_mask_dir, f'{obj_id}')
                if path.exists(current_soft_dir):
                    shutil.rmtree(current_soft_dir)
                
                # Move de volta a pasta de backup
                backup_soft_dir = path.join(backup_dir, 'soft_masks')
                shutil.move(backup_soft_dir, current_soft_dir)

            # 2. Restaurar Hard Masks (apenas frames afetados)
            for ti in info['frames_affected']:
                mask_name = self.res_man.names[ti]
                backup_mask_path = path.join(backup_dir, 'masks', mask_name + '.png')
                target_mask_path = path.join(self.res_man.mask_dir, mask_name + '.png')
                
                if path.exists(backup_mask_path):
                    shutil.copy2(backup_mask_path, target_mask_path)
                    # Invalidar cache do ResourceManager para recarregar do disco
                    self.res_man.invalidate(ti)
                    event_restored += 1

            # 3. Restaurar Label
            if info['label']:
                self.object_labels[obj_id] = info['label']
                self.save_labels()

            if info.get('model'):
                self.object_models[obj_id] = info['model']
                self.save_models()

            if info.get('size'): # .get() para compatibilidade caso info antigo não tenha size
                self.object_sizes[obj_id] = info['size']
                self.save_sizes()

            # 4. Limpeza e UI
            # Se restauramos o objeto que estamos vendo agora, atualiza
            if self.curr_object == obj_id:
                self.gui.update_object_label(info['label'])
                self.gui.update_object_model(info.get('model', ""))
                self.gui.update_object_size(info.get('size', ""))
            
            # Garante que o seletor de objetos vá até esse ID (caso fosse o último)
            if obj_id > self.num_objects:
                self.num_objects = obj_id
                self.cfg['num_objects'] = self.num_objects
                self.gui.object_dial.setMaximum(self.num_objects)

            self.gui.text(f"Object {obj_id} restored successfully.")
            self.last_deleted_info = None # Limpa o stack de undo (só 1 nível)
            self._log(lambda: self._undo_logged('restored', info))
            
            # Atualiza frame atual
            self.load_current_image_mask()
            self.show_current_frame()

        except Exception as e:
            self.gui.text(f"Error performing undo: {e}")
            log.error(f"Undo failed: {e}")
            if self.last_deleted_info is not None:  # not restored yet (else 'restored' logged)
                self._log(lambda: self._undo_logged('failed', info, event_restored))

    def complete_interaction(self):
        if self.interaction is not None:
            self.interaction = None

    def on_prev_frame(self, step=1):
        new_ti = max(0, self.curr_ti - step)
        self._set_frame_via('arrow', new_ti)

    def on_next_frame(self, step=1):
        new_ti = min(self.curr_ti + step, self.length - 1)
        self._set_frame_via('arrow', new_ti)

    def update_gpu_gauges(self):
        if 'cuda' in self.device:
            info = torch.cuda.mem_get_info()
            global_free, global_total = info
            global_free /= (2**30)
            global_total /= (2**30)
            global_used = global_total - global_free

            self.gui.gpu_mem_gauge.setFormat(f'{global_used:.1f} GB / {global_total:.1f} GB')
            self.gui.gpu_mem_gauge.setValue(round(global_used / global_total * 100))

            used_by_torch = torch.cuda.max_memory_allocated() / (2**30)
            self.gui.torch_mem_gauge.setFormat(f'{used_by_torch:.1f} GB / {global_total:.1f} GB')
            self.gui.torch_mem_gauge.setValue(round(used_by_torch / global_total * 100 / 1024))
        elif 'mps' in self.device:
            mem_used = mps.current_allocated_memory() / (2**30)
            self.gui.gpu_mem_gauge.setFormat(f'{mem_used:.1f} GB')
            self.gui.gpu_mem_gauge.setValue(0)
            self.gui.torch_mem_gauge.setFormat('N/A')
            self.gui.torch_mem_gauge.setValue(0)
        else:
            self.gui.gpu_mem_gauge.setFormat('N/A')
            self.gui.gpu_mem_gauge.setValue(0)
            self.gui.torch_mem_gauge.setFormat('N/A')
            self.gui.torch_mem_gauge.setValue(0)

    def on_gpu_timer(self):
        self.update_gpu_gauges()

    def update_memory_gauges(self):
        try:
            curr_perm_tokens = self.processor.memory.work_mem.perm_size(0)
            self.gui.perm_mem_gauge.setFormat(f'{curr_perm_tokens} / {curr_perm_tokens}')
            self.gui.perm_mem_gauge.setValue(100)

            max_work_tokens = self.processor.memory.max_work_tokens
            max_long_tokens = self.processor.memory.max_long_tokens

            curr_work_tokens = self.processor.memory.work_mem.non_perm_size(0)
            curr_long_tokens = self.processor.memory.long_mem.non_perm_size(0)

            self.gui.work_mem_gauge.setFormat(f'{curr_work_tokens} / {max_work_tokens}')
            self.gui.work_mem_gauge.setValue(round(curr_work_tokens / max_work_tokens * 100))

            self.gui.long_mem_gauge.setFormat(f'{curr_long_tokens} / {max_long_tokens}')
            self.gui.long_mem_gauge.setValue(round(curr_long_tokens / max_long_tokens * 100))

        except AttributeError as e:
            self.gui.work_mem_gauge.setFormat('Unknown')
            self.gui.long_mem_gauge.setFormat('Unknown')
            self.gui.work_mem_gauge.setValue(0)
            self.gui.long_mem_gauge.setValue(0)

    def on_work_min_change(self):
        if self.initialized:
            self.gui.work_mem_min.setValue(
                min(self.gui.work_mem_min.value(),
                    self.gui.work_mem_max.value() - 1))
            self.update_config()

    def on_work_max_change(self):
        if self.initialized:
            self.gui.work_mem_max.setValue(
                max(self.gui.work_mem_max.value(),
                    self.gui.work_mem_min.value() + 1))
            self.update_config()

    def update_config(self):
        if self.initialized:
            with open_dict(self.cfg):
                self.cfg.long_term['min_mem_frames'] = self.gui.work_mem_min.value()
                self.cfg.long_term['max_mem_frames'] = self.gui.work_mem_max.value()
                self.cfg.long_term['max_num_tokens'] = self.gui.long_mem_max.value()
                self.cfg['mem_every'] = self.gui.mem_every_box.value()

            self.processor.update_config(self.cfg)
            self._log(lambda: self._refresh_model(self._describe_propagator(), 'memory_params'))
            self._log(self._memory_params_changed)

    def on_clear_memory(self):
        event_tokens = self._log_capture(self._memory_tokens)
        self.processor.clear_memory()
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.processor.update_config(self.cfg)
        self.update_gpu_gauges()
        self.update_memory_gauges()
        self._log(lambda: self._emit(MemoryCleared(kind='all', tokens_before=event_tokens)))

    def on_clear_non_permanent_memory(self):
        event_tokens = self._log_capture(self._memory_tokens)
        self.processor.clear_non_permanent_memory()
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.processor.update_config(self.cfg)
        self.update_gpu_gauges()
        self.update_memory_gauges()
        self._log(lambda: self._emit(
            MemoryCleared(kind='non_permanent', tokens_before=event_tokens)))

    def on_import_mask(self):
        file_name = self.gui.open_file('Mask')
        if len(file_name) == 0:
            return

        mask = self.res_man.import_mask(file_name, size=(self.h, self.w))

        shape_condition = ((len(mask.shape) == 2) and (mask.shape[-1] == self.w)
                           and (mask.shape[-2] == self.h))

        object_condition = (mask.max() <= self.num_objects)

        if not shape_condition:
            self.gui.text(f'Expected ({self.h}, {self.w}). Got {mask.shape} instead.')
        elif not object_condition:
            self.gui.text(f'Expected {self.num_objects} objects. Got {mask.max()} objects instead.')
        else:
            self.gui.text(f'Mask file {file_name} loaded.')
            # objects of the mask about to be replaced (gone after import -> 'cleared')
            event_before = self._log_capture(
                lambda: sorted(measure.areas(self.curr_mask)) if self.curr_mask is not None
                else [])
            self.curr_image_torch = self.curr_prob = None
            self.curr_mask = mask
            self.show_current_frame()
            self.save_current_mask()
            self._log(lambda: self._emit(MaskImported(
                file=str(file_name), frames=[int(self.curr_ti)],
                objs=sorted(measure.areas(mask)), objs_before=event_before)))

        ''' 
        # --- INÍCIO DA CORREÇÃO ---
        max_id_in_mask = int(mask.max())
        if max_id_in_mask > self.num_objects:
            self.gui.text(f"Imported mask has {max_id_in_mask} objects. Updating app count from {self.num_objects}.")
            
            # Adiciona novos diretórios de objeto
            for new_id in range(self.num_objects + 1, max_id_in_mask + 1):
                self.res_man.add_object_directory(new_id)
            
            # Atualiza a contagem de objetos do app
            self.num_objects = max_id_in_mask
            self.cfg['num_objects'] = self.num_objects
            self.gui.object_dial.setMaximum(self.num_objects)
        # --- FIM DA CORREÇÃO ---

        # Agora que a contagem está correta, carregue a máscara
        self.gui.text(f'Mask file {file_name} loaded.')
        self.curr_image_torch = self.curr_prob = None
        self.curr_mask = mask
        self.show_current_frame()
        self.save_current_mask()
        '''

    def on_import_layer(self):
        file_name = self.gui.open_file('Layer')
        if len(file_name) == 0:
            return

        event_before = self._log_capture(lambda: [self.overlay_layer])
        self._try_load_layer(file_name)
        self._log(lambda: self._layer_imported(file_name, event_before))

    def _try_load_layer(self, file_name):
        try:
            layer = self.res_man.import_layer(file_name, size=(self.h, self.w))

            self.gui.text(f'Layer file {file_name} loaded.')
            self.overlay_layer = layer
            self.overlay_layer_torch = torch.from_numpy(layer).float().to(self.device) / 255
            self.show_current_frame()
        except FileNotFoundError:
            self.gui.text(f'{file_name} not found.')

    def on_set_save_visualization_mode(self):
        event_old = getattr(self, 'save_visualization_mode', None)
        self.save_visualization_mode = self.gui.save_visualization_combo.currentText()
        self._log(lambda: self._setting_changed('save_visualization_mode', event_old,
                                                self.save_visualization_mode))

    def on_save_soft_mask_toggle(self):
        event_old = getattr(self, 'save_soft_mask', None)
        self.save_soft_mask = self.gui.save_soft_mask_checkbox.isChecked()
        self._log(lambda: self._setting_changed('save_soft_mask', event_old, self.save_soft_mask))

    def on_mouse_motion_xy(self, x, y):
        self.last_ex = x
        self.last_ey = y

    def save_polylines(self) -> None:
        """
        Serializa self.negative_anchors para JSON no workspace.
        Formato: { "obj_id": [[frame_idx, x, y], ...], ... }
        """
        polylines_path = path.join(self.cfg['workspace'], 'polylines.json')
        try:
            serializable = {
                str(obj_id): [[t, float(x), float(y)] for (t, x, y) in anchors]
                for obj_id, anchors in self.negative_anchors.items()
            }
            with open(polylines_path, 'w') as f:
                json.dump(serializable, f, indent=4)
        except Exception as e:
            self.gui.text(f"Error saving polylines: {e}")


    def record_click(self, obj_id: int, frame_idx: int, x: float, y: float,
                     is_neg: bool, dims=None) -> None:
        """
        Registra um clique (positivo ou negativo) para o par (objeto, frame) e
        persiste imediatamente em clicks.json.

        Semântica acumulativa: os cliques são anexados por (objeto, frame) e
        NUNCA são apagados ao trocar de objeto — clicks.json reflete todos os
        cliques que geraram a máscara daquele objeto naquele frame. Workspaces
        legados (anteriores a esta feature) simplesmente não têm clicks.json.
        """
        frames = self.object_clicks.setdefault(obj_id, {})
        entry = frames.get(frame_idx)
        if entry is None:
            entry = {"pos": [], "neg": [], "dims": dims}
            frames[frame_idx] = entry
        elif dims is not None and not entry.get("dims"):
            entry["dims"] = dims

        point = [int(round(x)), int(round(y))]
        if is_neg:
            entry["neg"].append(point)
        else:
            entry["pos"].append(point)
        self.save_clicks()

    def save_clicks(self) -> None:
        """Serializa self.object_clicks para clicks.json no workspace."""
        try:
            serializable = {
                str(obj_id): {str(f): entry for f, entry in frames.items()}
                for obj_id, frames in self.object_clicks.items()
            }
            with open(self.clicks_file_path, 'w') as f:
                json.dump(serializable, f, indent=4)
        except Exception as e:
            self.gui.text(f"Error saving clicks: {e}")

    def load_clicks(self) -> None:
        """Carrega clicks.json, restaurando os cliques da sessão anterior."""
        if not path.exists(self.clicks_file_path):
            return
        try:
            with open(self.clicks_file_path, 'r') as f:
                data = json.load(f)
            self.object_clicks = {
                int(obj_id): {int(f): entry for f, entry in frames.items()}
                for obj_id, frames in data.items()
            }
        except Exception as e:
            log.error(f"Failed to load clicks: {e}")

    def on_add_connection(self, peer_id: int) -> None:
        a, b = self.curr_object, peer_id
        if b not in self.object_connections.get(a, []):
            self.object_connections.setdefault(a, []).append(b)
        if a not in self.object_connections.get(b, []):
            self.object_connections.setdefault(b, []).append(a)
        self.save_connections()
        self.gui.update_connections_ui(a)

    def on_remove_connection(self, peer_id: int) -> None:
        a, b = self.curr_object, peer_id
        if a in self.object_connections and b in self.object_connections[a]:
            self.object_connections[a].remove(b)
            if not self.object_connections[a]:
                del self.object_connections[a]
        if b in self.object_connections and a in self.object_connections[b]:
            self.object_connections[b].remove(a)
            if not self.object_connections[b]:
                del self.object_connections[b]
        self.save_connections()
        self.gui.update_connections_ui(a)

    def on_connection_click(self, action: str, x: float, y: float) -> None:
        if self.curr_mask is None:
            return

        target = int(self.curr_mask[int(y), int(x)])

        if action == 'pick':
            if target == 0:
                self.gui.text("Background clicked — no object selected.")
                return
            self.gui.text(f"Base object changed to ID {target}.")
            self.hit_number_key(target, origin='pick')

        elif action == 'left':
            if target == 0:
                return
            if target == self.curr_object:
                return
            self.on_add_connection(target)
            self.show_current_frame()

    def on_add_abstract_connection(self, kind: str) -> None:
        self.object_connections.setdefault(self.curr_object, []).append(kind)
        self.save_connections()
        self.gui.update_connections_ui(self.curr_object)

    def on_remove_abstract_connection(self, kind: str, occurrence_index: int) -> None:
        conns = self.object_connections.get(self.curr_object, [])
        occurrences = [(i, v) for i, v in enumerate(conns) if v == kind]
        if occurrence_index < len(occurrences):
            del conns[occurrences[occurrence_index][0]]
            if not conns:
                del self.object_connections[self.curr_object]
        self.save_connections()
        self.gui.update_connections_ui(self.curr_object)

    def load_connections(self) -> None:
        if path.exists(self.connections_file_path):
            try:
                with open(self.connections_file_path, 'r') as f:
                    data = json.load(f)
                self.object_connections = {int(k): v for k, v in data.items()}
                log.info(f"Loaded connections from {self.connections_file_path}")
            except Exception as e:
                log.error(f"Failed to load connections: {e}")

    def save_connections(self) -> None:
        try:
            with open(self.connections_file_path, 'w') as f:
                json.dump({str(k): v for k, v in self.object_connections.items()}, f, indent=4)
        except Exception as e:
            self.gui.text(f"Error saving connections: {e}")

    def load_possible_connections(self) -> None:
        if path.exists(self.possible_connections_file_path):
            try:
                with open(self.possible_connections_file_path, 'r') as f:
                    data = json.load(f)
                self.object_possible_connections = {int(k): int(v) for k, v in data.items()}
            except Exception as e:
                log.error(f"Failed to load possible_connections: {e}")
        else:
            self.save_possible_connections()

    def save_possible_connections(self) -> None:
        try:
            with open(self.possible_connections_file_path, 'w') as f:
                json.dump({str(k): v for k, v in self.object_possible_connections.items()}, f, indent=4)
        except Exception as e:
            log.error(f"Failed to save possible_connections: {e}")

    def on_possible_connections_changed(self, value: int) -> None:
        if not self.object_references.get(self.curr_object, False):
            return
        self.object_possible_connections[self.curr_object] = value
        self.save_possible_connections()

    def _refresh_possible_connections_ui(self, obj_id: int) -> None:
        is_ref = self.object_references.get(obj_id, False)
        if is_ref:
            value = self.object_possible_connections.get(obj_id, 0)
        else:
            ref_id = self._find_reference_for(obj_id)
            value = self.object_possible_connections.get(ref_id, 0) if ref_id else 0
        self.gui.update_possible_connections_ui(value, editable=is_ref)

    def _find_reference_for(self, obj_id: int) -> Optional[int]:
        label    = self.object_labels.get(obj_id, "")
        model    = self.object_models.get(obj_id, "")
        size     = self.object_sizes.get(obj_id, "")
        inverted = self.object_inverted.get(obj_id, False)
        all_ids = (set(self.object_labels) | set(self.object_models)
                   | set(self.object_sizes) | set(self.object_inverted)
                   | set(self.object_references))
        for candidate in all_ids:
            if candidate == obj_id:
                continue
            if not self.object_references.get(candidate, False):
                continue
            if (self.object_labels.get(candidate, "") == label
                    and self.object_models.get(candidate, "") == model
                    and self.object_sizes.get(candidate, "") == size
                    and (not self.use_inverted_flag
                         or self.object_inverted.get(candidate, False) == inverted)):
                return candidate
        return None

    def load_polylines(self) -> None:
        """
        Carrega polylines do disco, restaurando o estado da sessão anterior.
        Chamado no __init__, após a inicialização dos outros JSONs.
        """
        polylines_path = path.join(self.cfg['workspace'], 'polylines.json')
        if not path.exists(polylines_path):
            return
        try:
            with open(polylines_path, 'r') as f:
                data = json.load(f)
            self.negative_anchors = {
                int(k): [(int(t), float(x), float(y)) for (t, x, y) in v]
                for k, v in data.items()
            }
            total = sum(len(v) for v in self.negative_anchors.values())
            log.info(f"Carregadas {total} âncoras de polyline de {polylines_path}")
        except Exception as e:
            log.error(f"Falha ao carregar polylines: {e}")

    @property
    def h(self) -> int:
        return self.res_man.h

    @property
    def w(self) -> int:
        return self.res_man.w

    @property
    def T(self) -> int:
        return self.res_man.T
