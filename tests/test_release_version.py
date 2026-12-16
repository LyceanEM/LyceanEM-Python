"""The version a release from master gets (.github/scripts/next_version.py)."""
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("next_version",
                                               ROOT / ".github" / "scripts" / "next_version.py")
nv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nv)

TAGS_01 = [f"v0.1.{n}" for n in (13, 111, 112, 131)]


def test_first_release_of_a_series_is_x_y_0():
    assert nv.next_version("0.2", TAGS_01) == ("0.2.0", False)
    assert nv.next_version("0.2", TAGS_01 + ["0.1.131", "0.1.0"]) == ("0.2.0", False)


def test_next_patch_above_tags_and_pypi():
    assert nv.next_version("0.2", TAGS_01 + ["v0.2.0", "v0.2.1"]) == ("0.2.2", False)
    # published on PyPI but never tagged (a run that stopped after publishing): not reused
    assert nv.next_version("0.2", TAGS_01 + ["v0.2.0", "0.2.1"]) == ("0.2.2", False)
    assert nv.next_version("0.2", ["v0.2.9", "v0.2.10"]) == ("0.2.11", False)   # numeric, not text


def test_dev_and_other_versions_are_ignored():
    existing = TAGS_01 + ["v0.2.0", "0.2.1.dev4", "0.2.1rc1", "gallery-v0.2.0", "vnext"]
    assert nv.next_version("0.2", existing) == ("0.2.1", False)


def test_a_rerun_reuses_the_tag_on_the_commit():
    existing = TAGS_01 + ["v0.2.0", "v0.2.1"]
    assert nv.next_version("0.2", existing, at_head=["v0.2.1"]) == ("0.2.1", True)
    assert nv.next_version("0.2", existing, at_head=["v0.1.131"]) == ("0.2.2", False)


def test_a_new_series_starts_and_an_old_one_is_refused():
    existing = TAGS_01 + ["v0.2.0", "v0.2.5"]
    assert nv.next_version("0.3", existing) == ("0.3.0", False)
    assert nv.next_version("1.0", existing) == ("1.0.0", False)
    with pytest.raises(ValueError, match="raise the series"):
        nv.next_version("0.1", existing)
    with pytest.raises(ValueError, match="like 0.2"):
        nv.next_version("0.2.1", existing)


@pytest.mark.skipif(subprocess.run(["git", "--version"], capture_output=True).returncode != 0,
                    reason="needs git")
def test_outputs_from_a_repository(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "a")
    git("tag", "v0.1.131")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "b")
    monkeypatch.chdir(tmp_path)
    out = subprocess.run(["python", str(ROOT / ".github/scripts/next_version.py"), "--series",
                          "0.2", "--no-pypi"], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["version=0.2.0", "tag=v0.2.0", "reuse=false"]
    git("tag", "v0.2.0")
    out = subprocess.run(["python", str(ROOT / ".github/scripts/next_version.py"), "--series",
                          "0.2", "--no-pypi"], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["version=0.2.0", "tag=v0.2.0", "reuse=true"]
