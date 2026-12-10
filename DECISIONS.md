# HumanEval+ decisions

## Commands

### Start the backend and frontend

Open two PowerShell terminals at the repository root. Start the backend in the first terminal.

```powershell
cd backend
uv run python -m uvicorn token_viewer.api:app --host 127.0.0.1 --port 8000 --reload --reload-dir src
```

Start the frontend in the second terminal.

```powershell
cd frontend
npm run dev -- --host 127.0.0.1
```

Open [the HumanEval+ comparison](http://127.0.0.1:5173/humaneval.html).

### Generate, import, and grade

Run these in PowerShell from `backend/`. Grading uses the environment in `runner/`, and Nemotron generation uses `OPENROUTER_API_KEY` from your environment or `backend/.env`. [Setup](HUMANEVAL.md#2-run-it)

```powershell
# Generate echo answers and import the shared GPT-4 answers.
uv run python -m token_viewer.humaneval.cli generate echo
uv run python -m token_viewer.humaneval.cli import downloads/gpt-4_temp_0.0.zip

# Grade echo and GPT-4 with both suites.
uv run python -m token_viewer.humaneval.cli grade echo
uv run python -m token_viewer.humaneval.cli grade gpt-4_temp_0.0

# Generate the first 20 Nemotron answers through OpenRouter.
$tasks = 0..19 | ForEach-Object { "HumanEval/$_" }
uv run python -m token_viewer.humaneval.cli generate nemotron-openrouter-greedy @tasks

# Grade the saved Nemotron run with both suites.
uv run python -m token_viewer.humaneval.cli grade nemotron-openrouter-greedy--2a12f7b50599
```

Changing the Nemotron settings changes the run ID. Use the ID printed by `generate` to grade that run. For a quick base-only check of one task, run the following command.

```powershell
uv run python -m token_viewer.humaneval.cli grade echo HumanEval/0 --oracle base
```

### Repeat the Nemotron experiment

Run these from `backend/`. A repeat label starts a separate run with the same generation identity. Use the same label to resume that repeat.

```powershell
$tasks = 0..19 | ForEach-Object { "HumanEval/$_" }
uv run python -m token_viewer.humaneval.cli generate nemotron-openrouter-greedy @tasks --repeat repeat-1
uv run python -m token_viewer.humaneval.cli grade nemotron-openrouter-greedy--2a12f7b50599--repeat-1
```

In the comparison page, select the Nemotron experiment on both sides and choose a different run on each side.

### Try a smaller output limit

From `backend/`, run one task with a 16-token output limit and grade the new run.

```powershell
uv run python -m token_viewer.humaneval.cli generate nemotron-openrouter-greedy HumanEval/0 --max-tokens 16
uv run python -m token_viewer.humaneval.cli grade nemotron-openrouter-greedy--c92a52ba8baf
```

The override changes the generation identity for this experiment. Use the run ID printed by `generate` if you choose a different limit. The experiment picker shows the `max_tokens` value for each configuration.

### Generate and grade the five custom tasks

Run these commands from `backend/`. Both generation commands save answers for all five tasks. If you change the dataset or the generation settings, use the new run IDs printed by `generate`.

```powershell
uv run python -m token_viewer.humaneval.cli generate echo --dataset custom
uv run python -m token_viewer.humaneval.cli generate nemotron-openrouter-greedy --dataset custom
uv run python -m token_viewer.humaneval.cli grade echo-custom--f7b1c4b3dfcb
uv run python -m token_viewer.humaneval.cli grade nemotron-openrouter-greedy--760b93b964ef
```

Select **Echo (custom tasks)** with run `echo-custom--f7b1c4b3dfcb` on the comparison page. The saved Nemotron run `nemotron-openrouter-greedy--9e193e3e329b` shares the current prompts and tests, so it can be used for the demo. Open `Custom/DutchFlagFour` to see the reference swaps and Nemotron's failing input.

### Check status and share a run

```powershell
uv run python -m token_viewer.humaneval.cli status
uv run python -m token_viewer.humaneval.cli export nemotron-openrouter-greedy--2a12f7b50599
```

The export is under the repository's `exports/` folder. The receiving teammate puts the folder in their own `exports/` and runs this from `backend/`.

```powershell
uv run python -m token_viewer.humaneval.cli import ../exports/nemotron-openrouter-greedy--2a12f7b50599
```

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

## Milestone 3

- **Route and prompt.** The `nemotron-openrouter-greedy` entry sends one `humaneval-chat-v1` user message built from the dataset's `prompt` field. Requests sends the configured model and sampling fields with `reasoning.enabled` set to false. The saved request holds the body, while the key is passed in the HTTP header. Returned reasoning text and nonzero reasoning-token counts trigger a report naming the task. [Registry](backend/registry.toml) · [Request code](backend/src/token_viewer/humaneval/openrouter.py)
- **Generation identity.** The hash covers the dataset bytes, prompt template version, OpenRouter route and endpoint, the declared checkpoint, and the request settings. We use the declared Hugging Face commit as the checkpoint identifier because it identifies the published revision. Measured provider and model names come separately from the response. A change to the settings gets a new run directory. Adding task IDs extends the same run. [Generation code](backend/src/token_viewer/humaneval/generation.py)
- **Resume and failures.** The run saves each attempt and final status in its `answers.json`. A later call requests failed and missing tasks. It reuses normal, empty, and length-limited answers. The client sends at most one request per task per invocation. It stops on rate limits, configuration errors, or a retry deadline and records the applicable deadline for a later invocation. Other failures, such as a timeout or a 5xx without a retry hint, allow it to continue to the next task. [OpenRouter tests](backend/tests/test_humaneval_openrouter.py)
- **Live check.** Run `nemotron-openrouter-greedy--2a12f7b50599` saved answers for `HumanEval/0` through `HumanEval/19`. All 20 responses reported the Nvidia provider and zero reasoning tokens, with no reasoning text. The repeated generation requested zero new answers. The run passed all 20 tasks with each oracle. [Commands](HUMANEVAL.md#2-run-it)

## Milestone 4

- **Comparison and provenance.** The controller defaults to Nemotron and the shared GPT-4 run when available. Their base comparison is 20/20 for both models. On plus, Nemotron passes 20/20 and GPT-4 passes 19/20. The controller reads the saved request and verdicts, groups runs by generation identity, and counts distinct sets by task ID, answer status, content, and reasoning. Declared checkpoint fields come from the run metadata. Reported providers and models come from the answer records. [Comparison controller](backend/src/token_viewer/humaneval/store_controller.py)
- **Status.** The CLI reports answer coverage against the dataset and grading progress for each oracle against the saved answers. The Nemotron run is partial at 20/164 answers and has complete grading for both suites at 20/20. The status shows deliberately excluded tasks separately. [Commands](#check-status-and-share-a-run)
- **Sharing.** The export translates the local answer file and verdict ledger into the course's JSON Lines format. Each grading version has its own folder, and the active marker preserves which one the page displays. The exporter checks for configured keys, authorization headers and local paths. The importer validates manifests and hashes before publishing a complete folder. A repeated import of an identical exchange is reusable, and a conflicting run ID raises an error. [Exchange format](HUMANEVAL.md#7-the-exchange-format-version-1)

## Milestone 5

- **Deliberate repeat.** The sampling settings come from `registry.toml`. For `nemotron-openrouter-greedy`, they are `temperature = 0.0`, `top_p = 1.0`, and `max_tokens = 2048`. They contribute to the generation hash whose first 12 characters appear in the run ID. The repeat label is appended after that hash, so both runs share the same experiment identity. [Registry](backend/registry.toml) · [Repeat commands](#repeat-the-nemotron-experiment)
- **Result.** `repeat-1` sent the same 20 requests again. Five answer texts changed, and all 20 responses came back without reasoning. Both runs passed 20/20 base and 20/20 plus. The page groups them as 2 runs and 2 distinct answer sets. Pass@1 on each side uses the selected run's one answer per task.
- **Output limit.** On `HumanEval/0`, the 2048-token configuration produced a complete answer in 186 completion tokens and passed both suites. At 16 tokens, the response stopped mid-function with `finish_reason=length`. Both verdicts were `cut_off`, so pass@1 on this one shared task was 1/1 for the original configuration and 0/1 for the 16-token configuration. [Probe commands](#try-a-smaller-output-limit)
- **Custom dataset.** Binary search returns the first matching index or `-1`. The three- and four-color Dutch flag tasks sort in place. SumMax returns `(sum, maximum)` and tests all three of the proposed postconditions. Fibonacci starts at index zero. The prompts specify the sorting complexity, and the assertions check outputs and in-place updates. [Dataset](backend/tasks/custom.jsonl)
- **Four-color reference.** The Python solution follows the Dafny algorithm. Four boundaries separate red, white, unclassified, blue, and green. Each iteration shrinks the unclassified region, and every write swaps existing elements. A regression test uses distinct objects with equal ranks to check that the sort preserves their identities. [Reference](backend/tasks/custom.jsonl#L3) · [Regression test](backend/tests/test_humaneval_custom_tasks.py)
- **Custom results.** Both runs record the filename and SHA-256 in `run.json`. The grader checks that hash before grading and runs only base tests. Echo passed 5/5. Nemotron passed 4/5. Its four-color sort handles `2` and `3` identically and turns `[2, 3]` into `[3, 2]`. Both runs list all five tasks as excluded from plus. [Custom task commands](#generate-and-grade-the-five-custom-tasks)
