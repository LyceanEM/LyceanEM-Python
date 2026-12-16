"""``engine="auto"`` and the LYCEANEM_ENGINE environment variable."""
import pytest

import lyceanem as lem
from lyceanem import engines
from lyceanem.errors import EngineUnavailableError, InputError


def test_environment_variable_forces_numpy(monkeypatch):
    monkeypatch.setenv("LYCEANEM_ENGINE", "numpy")
    monkeypatch.setattr(engines, "_drjit_installed", lambda: True)    # even where Dr.Jit is present
    assert engines._auto_engine(None) == "numpy"
    assert lem.get_engine("auto").name == "numpy"


def test_environment_variable_forces_drjit_or_says_why(monkeypatch):
    monkeypatch.setenv("LYCEANEM_ENGINE", "DrJit ")
    assert engines._auto_engine(None) == "drjit"
    assert engines._auto_engine("double") == "numpy"                 # Dr.Jit is single only
    if "drjit" not in lem.available_engines():
        with pytest.raises(EngineUnavailableError):
            lem.get_engine("auto")


def test_unset_or_auto_keeps_the_usual_choice(monkeypatch):
    for value in (None, "", "auto"):
        if value is None:
            monkeypatch.delenv("LYCEANEM_ENGINE", raising=False)
        else:
            monkeypatch.setenv("LYCEANEM_ENGINE", value)
        monkeypatch.setattr(engines, "_drjit_installed", lambda: False)
        assert engines._auto_engine(None) == "numpy"
        monkeypatch.setattr(engines, "_drjit_installed", lambda: True)
        assert engines._auto_engine(None) == "drjit"
        assert engines._auto_engine("double") == "numpy"


def test_bad_value_is_an_input_error(monkeypatch):
    monkeypatch.setenv("LYCEANEM_ENGINE", "cuda")
    with pytest.raises(InputError, match="LYCEANEM_ENGINE"):
        lem.get_engine("auto")


def test_explicit_engine_ignores_the_variable(monkeypatch):
    monkeypatch.setenv("LYCEANEM_ENGINE", "drjit")
    assert lem.get_engine("numpy").name == "numpy"
