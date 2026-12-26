from dataclasses import asdict, dataclass
from typing import ClassVar, Optional


@dataclass(kw_only=True)
class Event:
    """Base class for audit events. Subclasses set NAME and add payload fields."""

    NAME: ClassVar[str]
    source: str = 'user'

    def data(self) -> dict:
        d = asdict(self)
        d.pop('source', None)
        return d


@dataclass(kw_only=True)
class SessionStart(Event):
    NAME: ClassVar[str] = 'session_start'
    source: str = 'system'
    workspace: str
    activation: str
    continuity: str
    git: dict
    env: dict
    n_frames: int
    height: int
    width: int
    n_objects: int
    n_masks_existing: int
    n_click_frames_existing: int
    scale_factor: float
    max_mask_minus_log_s: Optional[float] = None  # newest mask mtime - log mtime at startup


@dataclass(kw_only=True)
class SessionEnd(Event):
    NAME: ClassVar[str] = 'session_end'
    source: str = 'system'
    reason: str


@dataclass(kw_only=True)
class ModelActivated(Event):
    NAME: ClassVar[str] = 'model_activated'
    source: str = 'system'
    role: str
    descriptor: dict
    cause: str


@dataclass(kw_only=True)
class AppFocus(Event):
    NAME: ClassVar[str] = 'app_focus'
    active: bool


@dataclass(kw_only=True)
class MaskFirstSeen(Event):
    """Objects present in a mask loaded from disk that provenance cannot explain."""
    NAME: ClassVar[str] = 'mask_first_seen'
    source: str = 'auto'
    frame: int
    objs: list


@dataclass(kw_only=True)
class Click(Event):
    """One real user click (anchors injected afterwards are AutoNegativeAnchors)."""
    NAME: ClassVar[str] = 'click'
    obj: int
    frame: int
    x: float
    y: float
    positive: bool
    session_click_idx: int  # 0-based index within the click session
    kind: str  # first_annotation | correction_of_propagated | refinement | other
    latency_ms: float  # push_point + predict wall time
    area_before: int
    area_after_model: Optional[int]  # before the polyline barrier
    area_after_barrier: int
    suppressed_other_px: Optional[int]  # raw model px for obj dropped because another obj owns them
    via: str  # direct | bbox_center | yolo (accepted/edited YOLO box, deprecated)


@dataclass(kw_only=True)
class ClickSessionStart(Event):
    NAME: ClassVar[str] = 'click_session_start'
    obj: int
    frame: int


@dataclass(kw_only=True)
class ClickSessionEnd(Event):
    NAME: ClassVar[str] = 'click_session_end'
    obj: int
    frame: int
    cause: str
    n_clicks: int


@dataclass(kw_only=True)
class ClickIgnored(Event):
    NAME: ClassVar[str] = 'click_ignored'
    reason: str  # propagating | view_mode | out_of_bounds
    x: float
    y: float


@dataclass(kw_only=True)
class BboxDrawn(Event):
    NAME: ClassVar[str] = 'bbox_drawn'
    x1: float
    y1: float
    x2: float
    y2: float
    discarded: bool  # < 2 px on either side: no click follows


@dataclass(kw_only=True)
class AutoNegativeAnchors(Event):
    """Polyline vertices pushed to the clicker as negative clicks at a session's first click."""
    NAME: ClassVar[str] = 'auto_negative_anchors'
    source: str = 'auto'
    obj: int
    frame: int
    count: int


@dataclass(kw_only=True)
class BrushStroke(Event):
    """One brush/eraser stroke, press to release (or closed early, see ``closed_by``)."""
    NAME: ClassVar[str] = 'brush_stroke'
    obj: int
    frame: int
    tool: str  # selection tool at press: brush | eraser
    effective_erase: bool  # right button inverts the tool
    radius: int
    n_points: int
    path_px: float
    duration_s: float
    area_before: int
    area_after: int
    added_from_bg: int
    removed: int
    taken_from: dict  # {other_obj: px}
    bbox: Optional[list]  # [x1, y1, x2, y2] of changed pixels
    closed_by: str  # release | frame_change | object_change | session_end


@dataclass(kw_only=True)
class BrushSizeChanged(Event):
    NAME: ClassVar[str] = 'brush_size_changed'
    old: int
    new: int
    origin: str  # dial (dial or slider, debounced) | key


@dataclass(kw_only=True)
class ToolChanged(Event):
    NAME: ClassVar[str] = 'tool_changed'
    old: str
    new: str


@dataclass(kw_only=True)
class ModeChanged(Event):
    NAME: ClassVar[str] = 'mode_changed'
    old: str
    new: str


@dataclass(kw_only=True)
class ObjectSelected(Event):
    NAME: ClassVar[str] = 'object_selected'
    old: int
    new: int
    origin: str  # key | list | dial | pick | auto | other


@dataclass(kw_only=True)
class ObjectAdded(Event):
    NAME: ClassVar[str] = 'object_added'
    obj: int


@dataclass(kw_only=True)
class FrameCleared(Event):
    """Clear frame: every object's pixels in one frame (clicks.json is not touched)."""
    NAME: ClassVar[str] = 'frame_cleared'
    frame: int
    px_by_obj: dict  # {obj: px} before the clear
    clicks_by_obj: dict  # {obj: {'pos': n, 'neg': n}} recorded for this frame


@dataclass(kw_only=True)
class ObjectFrameCleared(Event):
    NAME: ClassVar[str] = 'object_frame_cleared'
    obj: int
    frame: int
    px_removed: int


@dataclass(kw_only=True)
class ObjectRemoved(Event):
    """Object removed from all frames; also emitted (frames=[]) when a dialog cancels it.

    ``failed=True``: the removal raised mid-way; ``frames`` lists only the frames whose mask was
    already written without the object. An undo backup exists only if the failure came after
    ``last_deleted_info`` was assigned (i.e. after the mask loop).
    """
    NAME: ClassVar[str] = 'object_removed'
    obj: int
    frames: list
    px_by_frame: dict  # {frame: px} before removal
    clicks_snapshot: Optional[dict]  # object_clicks[obj] deleted with it (undo does not restore)
    cancelled_at: Optional[str]  # None | gui_dialog | controller_dialog
    undo_backup_discarded: Optional[int]  # obj of the previous undo backup overwritten
    failed: bool = False


@dataclass(kw_only=True)
class Undo(Event):
    NAME: ClassVar[str] = 'undo'
    result: str  # restored | nothing_to_undo | failed
    obj: Optional[int]
    n_frames: int  # frames restored ('failed': restored before the error)
    seconds_since_remove: Optional[float]


@dataclass(kw_only=True)
class PolylineVertexAdded(Event):
    NAME: ClassVar[str] = 'polyline_vertex_added'
    obj: int
    frame: int
    x: float
    y: float
    n: int  # vertices of obj's polyline after the add (all frames)


@dataclass(kw_only=True)
class PolylineCleared(Event):
    NAME: ClassVar[str] = 'polyline_cleared'
    obj: int
    n_vertices: int
    frames: list


@dataclass(kw_only=True)
class _MaskEdit(Event):
    """``measure.edit_diff`` fields (None when no edit was applied)."""
    area_before: Optional[int] = None
    area_after: Optional[int] = None
    added_from_bg: Optional[int] = None
    removed: Optional[int] = None
    taken_from: Optional[dict] = None
    lost_to: Optional[dict] = None
    bbox: Optional[list] = None


@dataclass(kw_only=True)
class PolylineApplied(_MaskEdit):
    NAME: ClassVar[str] = 'polyline_applied'
    obj: int
    frame: int


@dataclass(kw_only=True)
class ExclusionPolygonApplied(_MaskEdit):
    NAME: ClassVar[str] = 'exclusion_polygon_applied'
    obj: int
    frame: int
    n_vertices: int
    ok: bool  # False: rejected (< 3 vertices), mask untouched


@dataclass(kw_only=True)
class MaskImported(Event):
    NAME: ClassVar[str] = 'mask_imported'
    file: str
    frames: list
    objs: list
    objs_before: Optional[list] = None  # objects in the mask it replaced (None: not captured)


@dataclass(kw_only=True)
class LayerImported(Event):
    NAME: ClassVar[str] = 'layer_imported'
    file: str


@dataclass(kw_only=True)
class ObjectAttributeChanged(Event):
    """Stored value before/after (None = not set); emitted only when they differ."""
    NAME: ClassVar[str] = 'object_attribute_changed'
    obj: int
    field: str  # label | model | size | reference | inverted
    old: object
    new: object


@dataclass(kw_only=True)
class PropagationStarted(Event):
    """Start branch of a propagation run (pause presses emit PropagationPauseRequested)."""
    NAME: ClassVar[str] = 'propagation_started'
    run_id: str
    start_frame: int
    direction: str  # forward | backward
    mode: str  # all | single
    single_obj: Optional[int]
    active_objects: list
    polyline_objects: list
    processor_recreated: bool
    sensory_cleared: bool
    trigger: str  # forward | backward | forward_selected | other


@dataclass(kw_only=True)
class ReferenceCommitted(Event):
    """Frame stored in permanent memory: implicit at run start (auto) or key C (user)."""
    NAME: ClassVar[str] = 'reference_committed'
    frame: int
    objects: list
    perm_tokens_before: Optional[int]
    perm_tokens_after: Optional[int]
    implicit: bool


@dataclass(kw_only=True)
class PropagationFrame(Event):
    NAME: ClassVar[str] = 'propagation_frame'
    source: str = 'auto'
    run_id: Optional[str]
    frame: int
    idx: int  # 1-based iteration within the run
    objects: dict  # {"<obj>": {area_before, area_after, iou}}; before = mask on disk
    preserved_px: int
    conflict_px: int
    overwrote_corrected: list
    ms: float


@dataclass(kw_only=True)
class PropagationEnded(Event):
    NAME: ClassVar[str] = 'propagation_ended'
    source: str = 'auto'
    run_id: Optional[str]
    end_frame: int
    n_frames: int
    duration_s: Optional[float]
    reason: str  # user_paused | yolo_new_object | video_boundary | loader_exhausted
    #              propagator_error


@dataclass(kw_only=True)
class PropagationPauseRequested(Event):
    NAME: ClassVar[str] = 'propagation_pause_requested'
    run_id: Optional[str]
    key: str  # handler that received the press


@dataclass(kw_only=True)
class MemoryCleared(Event):
    NAME: ClassVar[str] = 'memory_cleared'
    kind: str  # all | non_permanent
    tokens_before: dict  # {perm, work, long}; None where unavailable


@dataclass(kw_only=True)
class MemoryParamsChanged(Event):
    NAME: ClassVar[str] = 'memory_params_changed'
    params: dict


@dataclass(kw_only=True)
class FrameChanged(Event):
    """Frame navigation outside propagation (frames moved by a propagation run are not logged)."""
    NAME: ClassVar[str] = 'frame_changed'
    from_frame: int
    to_frame: int
    left_dirty: bool  # curr_frame_dirty when leaving from_frame
    origin: str  # slider | arrow | jump | playback


@dataclass(kw_only=True)
class Playback(Event):
    NAME: ClassVar[str] = 'playback'
    state: str  # start | stop


@dataclass(kw_only=True)
class VisChanged(Event):
    NAME: ClassVar[str] = 'vis_changed'
    field: str  # vis_mode
    old: object
    new: object


@dataclass(kw_only=True)
class SettingsChanged(Event):
    """Emitted only when old != new, except settings_dialog (old None, new = page opened)."""
    NAME: ClassVar[str] = 'settings_changed'
    field: str  # scale_factor | theme | output_fps | output_bitrate | save_visualization_mode
    #             | save_soft_mask | settings_dialog
    old: object
    new: object


@dataclass(kw_only=True)
class Export(Event):
    NAME: ClassVar[str] = 'export'
    kind: str  # visualization_video | binary_masks
    path: str
    params: dict


@dataclass(kw_only=True)
class Screenshot(Event):
    NAME: ClassVar[str] = 'screenshot'
    paths: dict  # {part: path} of the images saved
    frame: int
    obj: int
    failed: list  # parts that could not be saved


@dataclass(kw_only=True)
class DeprecatedFeatureUsed(Event):
    """YOLO ran (discontinued). frame/obj set when one mask is affected.

    Logs written before 2026-12-26 may also carry feature='cotracker' (removed since).
    """
    NAME: ClassVar[str] = 'deprecated_feature_used'
    feature: str  # yolo
    action: str  # yolo: load | init | accept | edit | auto_add
    frame: Optional[int]
    obj: Optional[int]
