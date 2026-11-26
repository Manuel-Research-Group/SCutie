import pytest

from gui.theme import TOKENS, stylesheet


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_stylesheet_uses_tokens(theme):
    qss = stylesheet(theme)
    for key in ("bg", "panel", "accent"):
        assert TOKENS[theme][key] in qss


def test_unknown_theme_raises():
    with pytest.raises(ValueError):
        stylesheet("blue")


def test_danger_and_pos_neg_values():
    assert TOKENS["dark"]["pos"] == "#16a34a"
    assert TOKENS["dark"]["neg"] == "#dc2626"
