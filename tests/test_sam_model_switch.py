"""Model menu state machine of MainController: one SAM server, two roles (fakes, no Qt/GPU)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gui.sam_server_manager import SamServerSettings


class _Error(RuntimeError):
    pass


class _Server:
    """SamServerManager stand-in."""
    log_path = 'log'

    def __init__(self):
        self.proc, self.stale, self.starts = None, False, []

    def running(self):
        return self.proc is not None

    def outdated(self, choice):
        return self.running() and self.stale

    def start(self, choice):
        self.proc, self.stale = object(), False
        self.starts.append(choice)

    def stop(self):
        self.proc = None

    def log_tail(self):
        return ''


@pytest.fixture
def ctrl(monkeypatch):
    import gui.main_controller as mc  # lazy, like the other fakes

    class Fake:
        def __getattr__(self, name):
            attr = getattr(mc.MainController, name, None)
            if attr is None or not callable(attr):
                raise AttributeError(name)
            return attr.__get__(self)

    monkeypatch.setattr(mc, 'SamServerError', _Error)
    monkeypatch.setattr(mc, 'SamPropagator', lambda *a, **k: MagicMock(name='sam'))
    c = Fake()
    c.answer = None  # what GET /info returns
    c._sam_info = lambda url: c.answer
    c.sam_settings, c.sam_server, c._sam_timer = SamServerSettings(), _Server(), MagicMock()
    c._sam_pending, c.propagating, c.interaction = None, False, None
    c.gui, c.device, c.num_objects = MagicMock(), 'cpu', 1
    c.cutie = c.cfg = c.ritm_ctrl = c.click_ctrl = c.processor = MagicMock()
    c.active_model_name, c.active_propagator = 'RITM', 'Cutie'
    c._log = c.update_memory_gauges = lambda *a: None
    return c


SAM3 = {'name': 'sam3', 'propagation': True}


def _active(c):
    return c.active_model_name, c.active_propagator


def test_one_start_serves_both_roles(ctrl):
    ctrl.set_segmentation_model('SAM3')
    ctrl.set_propagator('SAM3')
    assert ctrl.sam_server.starts == ['SAM3'] and _active(ctrl) == ('RITM', 'Cutie')
    ctrl.answer = SAM3
    ctrl._poll_sam_server()
    assert _active(ctrl) == ('SAM3', 'SAM3') and ctrl._sam_pending is None


def test_no_switch_while_propagating(ctrl):
    ctrl.set_propagator('SAM3')
    ctrl.answer, ctrl.propagating = SAM3, True
    ctrl._poll_sam_server()
    assert _active(ctrl) == ('RITM', 'Cutie')
    ctrl.propagating = False
    ctrl._poll_sam_server()
    ctrl.propagating = True
    ctrl.set_segmentation_model('SAM2.1')
    ctrl.stop_sam_server()
    assert _active(ctrl) == ('RITM', 'SAM3') and ctrl.sam_server.running()


def test_other_model_replaces_the_server_and_falls_back(ctrl):
    ctrl.sam_server.start('SAM3')
    ctrl.answer = SAM3
    ctrl.set_propagator('SAM3')
    ctrl.set_segmentation_model('SAM2.1')
    assert ctrl.sam_server.starts == ['SAM3', 'SAM2.1'] and _active(ctrl) == ('RITM', 'Cutie')


def test_changed_settings_restart_our_server(ctrl):
    ctrl.sam_server.start('SAM3')
    ctrl.answer, ctrl.sam_server.stale = SAM3, True
    ctrl.set_segmentation_model('SAM3')
    assert ctrl.sam_server.starts == ['SAM3', 'SAM3'] and ctrl._sam_pending is not None


def test_foreign_server_is_used_but_never_stopped(ctrl):
    ctrl.answer = SAM3
    ctrl.set_segmentation_model('SAM3')
    assert ctrl.active_model_name == 'SAM3'
    ctrl.stop_sam_server()
    ctrl.set_segmentation_model('SAM2.1')
    assert ctrl.active_model_name == 'SAM3' and ctrl.sam_server.starts == []


def test_stop_while_starting_clears_the_menu(ctrl):
    ctrl.set_segmentation_model('SAM3')
    ctrl.stop_sam_server()
    assert ctrl._sam_pending is None and not ctrl.sam_server.running()
    assert ctrl.gui.sync_model_menu.call_args.args == ('RITM', 'Cutie', {})


def test_failed_first_click_starts_over(ctrl):
    ctrl.interaction = SimpleNamespace(tar_obj=1)
    ctrl._click_failed(_Error('down'), is_new_interaction=False)
    assert ctrl.interaction is not None
    ctrl._click_failed(_Error('down'), is_new_interaction=True)
    assert ctrl.interaction is None and 'down' in ctrl.gui.text.call_args.args[0]
