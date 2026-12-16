# Contributing to GrayAI

Run `uv sync --locked --all-extras --all-groups` in a dedicated checkout. Use `uv run --no-sync` before each command below.

- `ruff check src tests examples/classification examples/detection examples/segmentation`
- `ruff format --check src tests`
- `pyright`
- `coverage run -m pytest` followed by `coverage report --fail-under=90`
- `mkdocs build --strict`

Add a focused test, a documented export, a working example and a Towncrier fragment such as `changes/123.feature` for user-facing changes. Keep providers lazy. Only callbacks depends on utils. Keep inference independent and the training loop in application code. Update the bilingual API tables and docstrings together.

Before release confirm license terms, repository identity and package ownership. Build from a clean checkout with `uv build --no-sources`. Use the manual release workflow only after acceptance. Configure separate TestPyPI and PyPI trusted publishers with protected GitHub environments.
