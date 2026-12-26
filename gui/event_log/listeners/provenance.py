import copy
import json
import os
from typing import Iterable, Optional

MANUAL_SOURCES = ('click', 'brush', 'bbox', 'polyline')
MANUAL_OPS = ('click', 'brush', 'erase', 'bbox', 'polyline', 'exclusion_polygon')


class ProvenanceTracker:
    """Materialised per-(frame, obj) view of how each mask came to be.

    Fed with bus envelopes (reads ``event``, ``data`` and ``models``). An entry's ``model`` is the id
    of the last model that wrote the mask (its descriptor is in the model_activated event); None
    when no model did, e.g. a brush-only mask. ``events.jsonl`` stays the source of
    truth; ``provenance.json`` can be rebuilt with ``from_events``.
    """

    def __init__(self, path: Optional[str]):
        self.path = path
        self._entries: dict = {}
        self._removed: dict = {}  # obj -> stack of {frame: entry copy or None}
        self._models: dict = {}  # role -> model id, of the event being handled
        self._dirty = False
        self.skipped_lines = 0  # malformed envelopes ignored by from_events
        self.first_error: Optional[str] = None  # repr of the first handler error in from_events

    # ---- queries ----
    def state(self, frame: int, obj: int) -> Optional[dict]:
        return self._entries.get((frame, obj))

    def classify_click(self, frame: int, obj: int, had_mask: bool) -> str:
        if not had_mask:
            return 'first_annotation'
        entry = self._entries.get((frame, obj))
        source = entry['source'] if entry else None
        if source == 'propagated':
            return 'correction_of_propagated'
        if source in MANUAL_SOURCES:
            return 'refinement'
        return 'other'

    def is_manually_edited(self, frame: int, obj: int) -> bool:
        entry = self._entries.get((frame, obj))
        if entry is None:
            return False
        return (entry['edited_after_propagation'] or entry['source'] in MANUAL_SOURCES
                or any(op in MANUAL_OPS for op in entry['ops']))

    def unknown(self, frame: int, objs: list) -> list:
        return [o for o in objs if (frame, o) not in self._entries]

    # ---- event handling ----
    def __call__(self, envelope: dict) -> None:
        handler = getattr(self, '_on_' + envelope['event'], None)
        if handler is not None:
            self._models = envelope.get('models') or {}
            handler(envelope.get('data') or {})

    def _set(self, frame, obj, source, run_id=None, model=None):
        self._entries[(int(frame), int(obj))] = {
            'source': source, 'run_id': run_id, 'model': model,
            'edited_after_propagation': False, 'ops': []}
        self._dirty = True

    def _edit(self, frame, obj, op, source=None):
        key = (int(frame), int(obj))
        entry = self._entries.get(key)
        if entry is None or entry['source'] == 'cleared':
            self._set(frame, obj, source or op)
            entry = self._entries[key]
            if (source or op) != op or op not in MANUAL_SOURCES:
                entry['ops'].append(op)
            return
        if entry['source'] == 'propagated':
            entry['edited_after_propagation'] = True
        entry['ops'].append(op)
        self._dirty = True

    def _on_propagation_frame(self, d):
        for obj, info in d['objects'].items():
            if info['area_after'] > 0:
                self._set(d['frame'], obj, 'propagated', d['run_id'],
                          self._models.get('propagator'))
            elif (int(d['frame']), int(obj)) in self._entries:
                # the run left no pixels: an older (e.g. manual) source would be stale
                self._set(d['frame'], obj, 'cleared', d['run_id'])

    def _on_click(self, d):
        self._edit(d['frame'], d['obj'], 'click')
        self._entries[(int(d['frame']), int(d['obj']))]['model'] = self._models.get('clicker')

    def _on_bbox_drawn(self, d):
        pass  # the resulting click carries via='bbox_center'

    def _on_brush_stroke(self, d):
        if d.get('effective_erase'):
            self._edit(d['frame'], d['obj'], 'erase', source='brush')
        else:
            self._edit(d['frame'], d['obj'], 'brush')
        for other in (d.get('taken_from') or {}):
            entry = self._entries.get((int(d['frame']), int(other)))
            if entry is not None:
                entry['ops'].append('taken_by_brush')
                self._dirty = True

    def _on_polyline_applied(self, d):
        self._edit(d['frame'], d['obj'], 'polyline')

    def _on_exclusion_polygon_applied(self, d):
        if d.get('ok') is False:
            return  # rejected (< 3 vertices): mask untouched
        self._edit(d['frame'], d['obj'], 'exclusion_polygon')

    def _on_frame_cleared(self, d):
        for obj in d['px_by_obj']:
            self._set(d['frame'], obj, 'cleared')

    def _on_object_frame_cleared(self, d):
        self._set(d['frame'], d['obj'], 'cleared')

    def _on_object_removed(self, d):
        if d.get('cancelled_at') is not None:
            return
        obj = int(d['obj'])
        snapshot = {int(f): copy.deepcopy(self._entries.get((int(f), obj))) for f in d['frames']}
        self._removed.setdefault(obj, []).append(snapshot)
        for f in snapshot:
            self._set(f, obj, 'cleared')

    def _on_undo(self, d):
        """Restore the entries snapshotted by the matching object_removed.

        ``result='failed'`` is ignored even when ``n_frames`` > 0: the event carries no reliable
        list of which frames were restored, so their entries stay 'cleared'.
        """
        if d.get('result') != 'restored' or d.get('obj') is None:
            return
        stack = self._removed.get(int(d['obj']))
        if not stack:
            return
        for f, entry in stack.pop().items():
            if entry is None:
                self._entries.pop((f, int(d['obj'])), None)
            else:
                self._entries[(f, int(d['obj']))] = entry
        self._dirty = True

    def _on_mask_first_seen(self, d):
        for obj in d['objs']:
            if (int(d['frame']), int(obj)) not in self._entries:
                self._set(d['frame'], obj, 'preexisting')

    def _on_mask_imported(self, d):
        gone = [o for o in (d.get('objs_before') or []) if o not in d['objs']]  # absent: old log
        for f in d['frames']:
            for obj in d['objs']:
                self._set(f, obj, 'import')
            for obj in gone:
                self._set(f, obj, 'cleared')

    def _on_deprecated_feature_used(self, d):
        if d.get('frame') is None or d.get('obj') is None:
            return
        key = (int(d['frame']), int(d['obj']))
        if key not in self._entries:
            self._set(*key, 'deprecated')
        self._entries[key]['ops'].append('deprecated')
        self._dirty = True

    # ---- persistence ----
    def entries_payload(self) -> dict:
        """The ``entries`` object of provenance.json: ``{'frame:obj': entry}`` in key order."""
        return {f'{f}:{o}': e for (f, o), e in sorted(self._entries.items())}

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        payload = {'v': 1, 'entries': self.entries_payload()}
        tmp = self.path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp, self.path)
        self._dirty = False

    @classmethod
    def from_events(cls, lines: Iterable[str], path: Optional[str] = None) -> 'ProvenanceTracker':
        """Rebuild state by replaying ``events.jsonl`` lines (the source of truth).

        This is the startup path: pass the provenance.json ``path`` so later events continue from
        the replayed state and the first ``save()`` writes the full set. Malformed lines (truncated
        tail, non-dict, missing keys) are skipped and counted in ``skipped_lines``; the repr of the
        first handler exception is kept in ``first_error``.
        """
        tracker = cls(path)
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                envelope = json.loads(line)
                if not isinstance(envelope, dict) or not isinstance(envelope.get('event'), str):
                    raise ValueError('not an envelope')
            except ValueError:
                tracker.skipped_lines += 1
                continue
            try:
                tracker(envelope)
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                tracker.skipped_lines += 1
                if tracker.first_error is None:
                    tracker.first_error = repr(e)
        tracker._dirty = bool(tracker._entries)
        return tracker
