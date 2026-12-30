# Instructions for coding agents (mllab library)

This repository is the mllab library and its project template. Projects created from the
template get template/AGENTS.md; this file is for work on the library itself.

## Layout

- src/mllab/: the package. tests/: pytest. template/: what Copier copies into projects.
- copier.yml: template settings. README.md: library docs. template/README_MLLAB.md: project docs.

## Rules

- Git: only commands that change nothing (`status`, `diff`, `log`, `show`). The user makes every
  commit and tag; at the end of a step, say that it is ready and list the changed files.
- Run `pixi run test` after every change; all tests must pass (GPU tests are skipped without CUDA).
- Pinned versions live in pyproject.toml and template/pixi.toml.jinja; change both
  (tests/test_template.py checks they match). Pins must exist on conda-forge for win-64 and linux-64.
- The package declares no dependencies (`dependencies = []`); the environment comes from the template.
- New package code only if all three hold: every project of its area needs it; no existing package does it
  without a heavy or unusual dependency; the library underneath is still used directly through its
  own API (mllab fills a documented extension point, like tqdm's `file=`, and hides nothing).
  A function that re-exposes another library's parameters fails the third test.
- Area subpackages are named `mllab.tabular`, `mllab.nlp`, `mllab.vision` and `mllab.audio`. Create one
  only together with its first function that passes the rule above; no empty subpackages. What several
  areas use stays in `mllab.*`.
- Messages: English, ASCII only, through mllab.log ([INFO], [SUCCESS], [WARNING], [FAIL]).
- Docstrings: one line; parameters only when not obvious. Comments only for "why", one line,
  where the code would otherwise look wrong. Long explanations go to template/README_MLLAB.md.
- Code must work on Windows and Linux: pathlib, ASCII output, no memory-mapped files that are
  deleted later, no file handles left open.
- Functions take explicit parameters with defaults; no hidden global settings.
- Copier tasks run only on copy (`_copier_operation == 'copy'`).
- Template files that projects extend (`pixi.toml`, `.gitignore`): projects add lines at the end
  of a table or file, so the template changes nothing right before those places, and what changes
  every release (the `[pypi-dependencies.mllab]` table) stays apart from them. Otherwise
  `copier update` reports a conflict in every project. `.gitignore` and `.gitattributes` end with a
  newline, or a line appended by a tool merges with the last rule.
- template/ docs are read by agents in every project: no names, data or results of specific
  projects. Examples use placeholders or facts that hold in any project.
- Release: same number in pyproject.toml `version` and the git tag `vX.Y.Z`.
