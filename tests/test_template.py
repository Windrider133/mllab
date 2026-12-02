import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEV_ONLY = {"pytest", "copier"}


def _render(tmp_path, data, git_tag=None):
    from copier import run_copy

    src = tmp_path / "tpl"
    shutil.copytree(ROOT / "template", src / "template")
    shutil.copy(ROOT / "copier.yml", src)
    if git_tag:
        for cmd in (["init", "-q"], ["add", "-A"],
                    ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "t"], ["tag", git_tag]):
            subprocess.run(["git", *cmd], cwd=src, check=True)
    dst = tmp_path / "Moj Projekat"
    run_copy(str(src), str(dst), data=data, defaults=True, unsafe=True, skip_tasks=True, quiet=True)
    return src, dst


def test_project_files_and_pins_match_library(tmp_path):
    _, dst = _render(tmp_path, {"mllab_path": str(ROOT)})
    for name in ("pixi.toml", ".gitignore", ".gitattributes", ".copier-answers.yml", "AGENTS.md",
                 "README_MLLAB.md", "data/raw/.gitkeep", "data/processed/.gitkeep"):
        assert (dst / name).exists(), name

    project = tomllib.loads((dst / "pixi.toml").read_text())
    library = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pixi"]
    assert project["workspace"]["name"] == "moj-projekat"
    assert project["workspace"]["platforms"] == library["workspace"]["platforms"]
    lib_deps = {k: v for k, v in library["dependencies"].items() if k not in DEV_ONLY}
    assert project["dependencies"] == lib_deps                 # pins identical in both places
    assert project["activation"]["env"] == library["activation"]["env"]
    assert project["pypi-dependencies"]["mllab"] == {"path": ROOT.as_posix(), "editable": True}

    assert "data/processed/*" in (dst / ".gitignore").read_text()
    assert "data/raw/** filter=lfs" in (dst / ".gitattributes").read_text()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_mode_pins_template_commit(tmp_path):
    src, dst = _render(tmp_path, {}, git_tag="v9.9.9")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True,
                         check=True).stdout.strip()
    project = tomllib.loads((dst / "pixi.toml").read_text())
    assert project["pypi-dependencies"]["mllab"]["rev"] == sha
    assert "_commit: v9.9.9" in (dst / ".copier-answers.yml").read_text()