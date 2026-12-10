# HumanEval+ decisions

## Milestone 1

- **Inputs and echo.** We checked the size and SHA-256 of the three HumanEval+ files and the GPT-4 archive against the pinned values. `generate echo` reads the task ID, prompt, and reference solution from the compressed JSONL dataset. It combines the prompt and solution into a chat-shaped answer locally. [Source manifest](backend/sources.toml)
- **Store layout.** Each run has one `answers.json` keyed by task ID under the Git-ignored `backend/runs/`. This lets us load the 164-task answer set in one read and look up a task by ID. The folder name is the current run key. For GPT-4, `run.json` keeps the archive name and the generation settings from `args.txt`, with the original requests marked unrecorded. [CLI](backend/src/token_viewer/humaneval/cli.py)
- **Saving and resuming.** Echo skips task IDs already on disk. After each new answer, it writes the full answer set to a temporary file in the run folder and replaces `answers.json`. If Windows refuses the replacement because the target is open, the previous complete file is still available. Rerunning after the lock clears resumes from the saved answers. [Store](backend/src/token_viewer/humaneval/store.py)
- **From store to page.** The CLI writes raw echo responses and imported GPT-4 code records. The store reader converts both to `StoredAnswer` objects in memory. The controller rereads the store on page requests, pairs answers by task ID, and builds the view model. The frontend displays the comparison with original prompt equality marked unknown. [Controller](backend/src/token_viewer/humaneval/store_controller.py)
- **Checks.** Both echo reruns reported `0 saved, 164 reused`. The interruption test stops after the first real save and verifies that the restart generates only the remaining answer. The comparison API returned all 164 tasks with answers on both sides. [Resume test](backend/tests/test_humaneval_cli.py)

## Milestone 2

- **Test suites.** Grade preparation matches tasks by ID. Base uses the `test` field from `HumanEvalPlus.jsonl.gz`, and plus uses the `test` field from `HumanEvalPlus-OriginFmt.jsonl.gz`. We exclude `HumanEval/32` from plus because some added inputs have a zero leading coefficient, which violates the task's contract. Base still includes the task. [Grading inputs](backend/src/token_viewer/humaneval/grade.py)
- **Extraction, version 2.** Extract code from the saved answer content. For fenced answers, accept closing backticks on the last code line and prefer the block defining the task's entry point when there are several Python blocks. Preserve bare programs for the runner, including programs with syntax errors. [Extractor](backend/src/token_viewer/humaneval/extract.py)

  An answer for a task with the entry point `add` can contain these two blocks.

  ````markdown
  ```python
  add = lambda a, b: a + b
  ```

  ```python
  print(add(1, 2))
  ```
  ````

  The AST sees an assignment in the first block and a call in the second. The entry-point check looks for `def` or `async def`, so extraction falls back to the first block. That gives the runner a callable named `add` to test.

- **Runner.** The CLI starts the pinned runner interpreter once per runnable answer and test suite, with a fresh temporary working folder, a 30-second limit, and a minimal environment free of provider credentials. The worker loads the saved program in its own namespace. It loads the benchmark prompt and test code together in a separate namespace so helpers such as `encode_cyclic` are available to the tests. It also binds the real candidate under its task name for tests like `HumanEval/33` that call it directly. The worker has the filesystem and network access of the current user. [Launcher](backend/src/token_viewer/humaneval/runner.py) · [Worker](runner/run_task.py)
- **Runner checks.** Echo passed all 164 base tests and all 163 included plus tests. GPT-4 passed 146 of 164 base tests and 133 of 163 included plus tests in this local run. The runner tests check timeouts, failure causes, prompt helpers, and separation of the answer and test namespaces. [Runner tests](backend/tests/test_humaneval_runner.py)
