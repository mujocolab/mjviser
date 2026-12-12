"""Tests for the CLI path resolution logic."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import mjviser.__main__ as cli
from mjviser.__main__ import _resolve_path


@pytest.fixture
def model_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  """Create a directory tree with some XML files and cd into it."""
  (tmp_path / "a" / "humanoid").mkdir(parents=True)
  (tmp_path / "b").mkdir()
  (tmp_path / "a" / "humanoid" / "humanoid.xml").write_text("<mujoco/>")
  (tmp_path / "a" / "ant.xml").write_text("<mujoco/>")
  (tmp_path / "b" / "humanoid_100.xml").write_text("<mujoco/>")
  monkeypatch.chdir(tmp_path)
  return tmp_path


def test_exact_path(model_tree: Path) -> None:
  result = _resolve_path(str(model_tree / "a" / "ant.xml"))
  assert result == model_tree / "a" / "ant.xml"


def test_relative_path(model_tree: Path) -> None:
  result = _resolve_path("a/ant.xml")
  assert result == Path("a/ant.xml")


def test_single_match(model_tree: Path) -> None:
  result = _resolve_path("ant")
  assert result.name == "ant.xml"


def test_multiple_matches_picks_first_by_default(
  model_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setattr("builtins.input", lambda _: "")
  result = _resolve_path("humanoid")
  assert result == model_tree / "a" / "humanoid" / "humanoid.xml"


def test_multiple_matches_user_selects(
  model_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setattr("builtins.input", lambda _: "2")
  result = _resolve_path("humanoid")
  assert result == model_tree / "b" / "humanoid_100.xml"


@pytest.mark.parametrize("choice", ["0", "-1", "3"])
def test_multiple_matches_rejects_out_of_range_selection(
  choice: str,
  model_tree: Path,
  monkeypatch: pytest.MonkeyPatch,
  capsys: pytest.CaptureFixture[str],
) -> None:
  monkeypatch.setattr("builtins.input", lambda _: choice)
  with pytest.raises(SystemExit, match="1"):
    _resolve_path("humanoid")
  assert "Select a number between 1 and 2." in capsys.readouterr().err


def test_no_matches(model_tree: Path) -> None:
  with pytest.raises(SystemExit):
    _resolve_path("nonexistent")


def test_glob_passthrough(model_tree: Path) -> None:
  """If the query contains a wildcard, use it as a glob directly."""
  result = _resolve_path("**/ant*")
  assert result.name == "ant.xml"


def test_directory_name_does_not_short_circuit(
  model_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A directory named 'humanoid' should not be returned as-is."""
  monkeypatch.setattr("builtins.input", lambda _: "1")
  result = _resolve_path("humanoid")
  assert result.is_file() or result.suffix == ".xml"


def test_directory_path_searches_inside(
  model_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Passing a directory path should find XMLs inside it."""
  result = _resolve_path(str(model_tree / "a" / "humanoid"))
  assert result.name == "humanoid.xml"


def test_main_passes_port_to_server(monkeypatch: pytest.MonkeyPatch) -> None:
  received: dict[str, object] = {}

  monkeypatch.setattr(sys, "argv", ["mjviser", "robot.xml", "--port", "9123"])
  monkeypatch.setattr(cli, "_resolve_path", lambda _: Path("robot.xml"))
  monkeypatch.setattr(
    cli,
    "mujoco",
    SimpleNamespace(
      MjModel=SimpleNamespace(from_xml_path=lambda _: object()),
      MjData=lambda model: object(),
    ),
  )
  monkeypatch.setattr(
    cli,
    "viser",
    SimpleNamespace(
      ViserServer=lambda port: received.update(port=port) or SimpleNamespace()
    ),
  )
  monkeypatch.setattr(cli, "Viewer", lambda *a, **kw: SimpleNamespace(run=lambda: None))

  cli.main()

  assert received["port"] == 9123
