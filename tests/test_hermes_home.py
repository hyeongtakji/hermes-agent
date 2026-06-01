from pathlib import Path

from hermes_constants import get_hermes_home


def test_hermes_home_expands_environment_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", "$HOME/.hermes")

    assert get_hermes_home() == Path(tmp_path) / ".hermes"
