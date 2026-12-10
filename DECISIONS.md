# HumanEval+ decisions

## Milestone 1

- **Inputs and echo.** We checked the size and SHA-256 of the three HumanEval+ files and the GPT-4 archive against the pinned values. `generate echo` reads the task ID, prompt, and reference solution from the compressed JSONL dataset. It combines the prompt and solution into a chat-shaped answer locally. [Source manifest](backend/sources.toml)
- **Store layout.** Each run has one `answers.json` keyed by task ID under the Git-ignored `backend/runs/`. This lets us load the 164-task answer set in one read and look up a task by ID. The folder name is the current run key. For GPT-4, `run.json` keeps the archive name and the generation settings from `args.txt`, with the original requests marked unrecorded. [CLI](backend/src/token_viewer/humaneval/cli.py)
- **Saving and resuming.** Echo skips task IDs already on disk. After each new answer, it writes the full answer set to a temporary file directly beside `answers.json` and replaces it. The temporary file inherits the run folder's permissions on Windows. The verdict store uses the same writer. If Windows refuses the replacement because the target is open, the previous complete file is still available. Rerunning after the lock clears resumes from the saved answers. [Store](backend/src/token_viewer/humaneval/store.py)
- **From store to page.** The CLI writes raw echo responses and imported GPT-4 code records. The store reader converts both to `StoredAnswer` objects in memory. The controller rereads the store on page requests, pairs answers by task ID, and builds the view model. The frontend displays the comparison with original prompt equality marked unknown. [Controller](backend/src/token_viewer/humaneval/store_controller.py)
- **Checks.** Both echo reruns reported `0 saved, 164 reused`. The interruption test stops after the first real save and verifies that the restart generates only the remaining answer. The comparison API returned all 164 tasks with answers on both sides. [Resume test](backend/tests/test_humaneval_cli.py)

## Milestone 2

- **Test suites.** Grade preparation matches tasks by ID. Base uses the `test` field from `HumanEvalPlus.jsonl.gz`, and plus uses the `test` field from `HumanEvalPlus-OriginFmt.jsonl.gz`. We exclude `HumanEval/32` from plus because some added inputs violate its requirement that the last coefficient be nonzero. Base still includes the task. [Grading inputs](backend/src/token_viewer/humaneval/grade.py)

  The **leading coefficient** multiplies the highest power of `x`. This task lists coefficients from lowest to highest power. For example, `[1, 0, 1, -2]` represents `1 + x² − 2x³`, so its leading coefficient is `-2`. The task requires an even number of coefficients and a nonzero last coefficient. Together these make the degree odd, which guarantees a real root.

  If the last coefficient is zero, the highest term vanishes. For example, `[1, 0, 1, 0]` represents `1 + x²`, which is always positive and has no real root. This is the kind of input that makes the plus tests invalid for this task.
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

- **Runner.** The CLI starts the pinned runner interpreter once per runnable answer and test suite, with a fresh temporary working folder, a 30-second limit, and a minimal environment free of provider credentials. All assertions in that suite's `check(candidate)` share the child process, and the CLI waits before starting the next child. The worker loads the saved program in its own namespace. It loads the benchmark prompt and test code together in a separate namespace so helpers such as `encode_cyclic` are available to the tests. It also binds the real candidate under its task name for tests like `HumanEval/33` that call it directly. The worker has the filesystem and network access of the current user. [Launcher](backend/src/token_viewer/humaneval/runner.py) · [Worker](runner/run_task.py)
- **Runner checks.** Echo passed all 164 base tests and all 163 included plus tests. GPT-4 passed 146 of 164 base tests and 133 of 163 included plus tests in this local run. The runner tests check timeouts, failure causes, prompt helpers, and separation of the answer and test namespaces. [Runner tests](backend/tests/test_humaneval_runner.py)
- **Verdict storage and reuse.** Each run keeps `verdicts.json` beside `answers.json`. Grading saves each result by replacing the file atomically, with a lock around the read and update. The verdict identity hashes the run folder key, suite tests and their prompts, exclusions, extractor version, runner code, timeout, and the runner's Python and NumPy versions. Each record also fingerprints its answer. An unchanged answer and configuration reuse the verdict. Environment or pipeline failures are retried, and a change to the grading settings keeps the earlier verdicts under their own identity. Both full reruns reused 328 verdict records, including the plus exclusion. [Verdict store](backend/src/token_viewer/humaneval/verdicts.py)
- **Shared pass@1.** The page reads the active verdicts from disk. For each suite, both sides use the same set of tasks with a pass or fail under matching grading settings. Exclusions, ungraded answers, and environment or pipeline failures stay out of that set. With one greedy answer per task, pass@1 is the fraction of these saved answers that pass. [Comparison controller](backend/src/token_viewer/humaneval/store_controller.py)

| Run | Base | Plus |
|---|---:|---:|
| Echo | 164/164 (100%) | 163/163 (100%) |
| GPT-4, local | 146/164 (89.0%) | 133/163 (81.6%) |
| GPT-4, EvalPlus leaderboard | 145/164 (88.4%) | 130/164 (79.3%) |

- **Base difference.** Comparing the same programs with the reference outputs on `base_input` yielded 145 passes. Only `HumanEval/95` changed. The original assertions reject the integer key `5`. The reference comparison also rejects the string key `"5"`, which the imported answer accepts as lowercase. [EvalPlus evaluator](https://github.com/evalplus/evalplus/blob/v0.1.0/evalplus/evaluate.py)
- **Plus difference.** The reason for the three-pass gap between our local result and the published EvalPlus result is unknown. [Published leaderboard results](https://evalplus.github.io/results.json)
