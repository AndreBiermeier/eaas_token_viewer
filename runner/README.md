# The runner environment

The interpreter that runs model code for the HumanEval+ tests: Python 3.13.7 with numpy 2.5.5, and nothing else. It is a uv project of its own, apart from the back end, for two reasons: the code under test sees none of the back end's packages, and every verdict can name the exact Python and numpy it was graded with, so that verdicts from different machines compare.

Set it up once, in a terminal in this folder:

```console
uv sync
```

Your runner then starts this environment's interpreter directly, never through `uv run` for each task:

- Windows: `runner/.venv/Scripts/python.exe`
- macOS, Linux and WSL: `runner/.venv/bin/python`

The backend launcher starts `run_task.py` once per answer and oracle. The worker reads a JSON request and writes a JSON verdict in its temporary working folder. [Launcher](../backend/src/token_viewer/humaneval/runner.py) · [Worker](run_task.py) · [Runner limits](../HUMANEVAL.md#6-the-tests-without-docker)

In WSL, set this environment up inside WSL, as the back end: never share `.venv` with Windows.
