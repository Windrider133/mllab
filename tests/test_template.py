import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEV_ONLY = {"pytest", "copier"}
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


def _render(tmp_path, data, git_tag=None):
    from copier import run_copy

    src = tmp_path / "tpl"
    shutil.copytree(ROOT / "template", src / "template")
    shutil.copy(ROOT / "copier.yml", src)
    if git_tag:
        _git(src, "init", "-q")
        _git(src, "add", "-A")
        _git(src, "commit", "-qm", "t")
        _git(src, "tag", git_tag)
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


def test_extended_files_end_with_newline():
    for name in (".gitignore", ".gitattributes"):                 # a line appended by a tool must not merge
        assert (ROOT / "template" / name).read_bytes().endswith(b"\n"), name


def test_tasks_run_only_when_creating_a_project():
    config = yaml.safe_load((ROOT / "copier.yml").read_text())
    for task in config["_tasks"]:
        assert "_copier_operation == 'copy'" in task["when"], task


@needs_git
def test_git_mode_pins_template_commit(tmp_path):
    src, dst = _render(tmp_path, {}, git_tag="v9.9.9")
    project = tomllib.loads((dst / "pixi.toml").read_text())
    assert project["pypi-dependencies"]["mllab"]["rev"] == _git(src, "rev-parse", "HEAD")
    answers = (dst / ".copier-answers.yml").read_text()
    assert "_commit: v9.9.9" in answers and "mllab_path" not in answers


@needs_git
def test_update_keeps_dev_path_without_conflicts(tmp_path):
    from copier import run_update

    src, dst = _render(tmp_path, {"mllab_path": str(ROOT)}, git_tag="v1.0.0")
    assert "mllab_path:" in (dst / ".copier-answers.yml").read_text()
    _git(dst, "init", "-q")
    _git(dst, "add", "-A")
    _git(dst, "commit", "-qm", "project")

    with open(src / "template" / "README_MLLAB.md", "a") as f:
        f.write("\nnew line\n")
    _git(src, "commit", "-qam", "change")
    _git(src, "tag", "v1.0.1")

    run_update(str(dst), defaults=True, overwrite=True, unsafe=True, quiet=True)   # tasks enabled
    pixi_toml = (dst / "pixi.toml").read_text()
    assert "<<<<<<<" not in pixi_toml
    assert tomllib.loads(pixi_toml)["pypi-dependencies"]["mllab"] == {"path": ROOT.as_posix(), "editable": True}
    assert "new line" in (dst / "README_MLLAB.md").read_text()
    assert "_commit: v1.0.1" in (dst / ".copier-answers.yml").read_text()
    assert not (dst / ".pixi").exists()                      # no "pixi install" ran during the update



@needs_git
def test_gitattributes_parse_and_apply(tmp_path):
    _, dst = _render(tmp_path, {"mllab_path": str(ROOT)})
    _git(dst, "init", "-q")
    result = subprocess.run(["git", "check-attr", "eol", "filter", "--", "pixi.toml", "data/raw/x.csv"],
                            cwd=dst, check=True, capture_output=True, text=True)
    assert result.stderr == ""                                  # every line parses
    assert "pixi.toml: eol: lf" in result.stdout
    assert "data/raw/x.csv: filter: lfs" in result.stdout
