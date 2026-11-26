from gui.gui_utils import progressbar_visible


def test_visible_while_propagating_even_at_zero():
    assert progressbar_visible(0.0, propagating=True) is True


def test_visible_during_other_long_tasks():
    # exports and "remove object" report progress without a propagation running
    assert progressbar_visible(0.4, propagating=False) is True


def test_hidden_when_idle_or_finished():
    assert progressbar_visible(0.0, propagating=False) is False
    assert progressbar_visible(1.0, propagating=False) is False
