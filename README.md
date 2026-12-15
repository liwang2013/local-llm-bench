# Local LLM Bench

How much memory and response time can a local assistant save by moving from Q8_0 to Q4_K_M? Can it still recover when a tool fails or a user supplies the wrong job ID?

**Phase 2 is available.** Validate a JSONL question set offline, preview its request count, and run a scored Quick benchmark across four Gemma 4 configurations. The smoke test remains available for checking the local inference setup.

## Install

Use Python 3.11+, macOS on Apple Silicon, LM Studio with its llama.cpp runtime, the [lms CLI](https://lmstudio.ai/docs/cli), and `lsof`. These commands assume a shell in the project root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps .
python -m unittest discover -v
```

## Validate and preview offline

These commands and the unit tests work without running LM Studio or downloading weights.

```sh
python -m bench validate
python -m bench validate --dataset examples/custom.jsonl
python -m bench run --preset quick --dry-run
python -m bench run --preset standard --dataset examples/custom.jsonl --dry-run
```

## Prepare LM Studio

For live inference, download the following files through LM Studio. The [manifest](configs/models.yaml) pins the source revisions, byte counts and SHA-256 digests. Budget about 37 GB for text weights plus space for any extra files LM Studio downloads.

| ID | Pinned source | Filename |
| --- | --- | --- |
| A | [12B](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/tree/fc034cfff751157913579611efad8462ac1be606) | `gemma-4-12b-it-Q4_K_M.gguf` |
| B | 12B | `gemma-4-12b-it-Q6_K.gguf` |
| C | 12B | `gemma-4-12b-it-Q8_0.gguf` |
| D | [E4B](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/bfc15c382204943c3a8fff0c750b94ae2364d7a3) | `gemma-4-E4B-it-Q6_K.gguf` |

Start the local server if stopped. Leave other models unloaded. The CLI refuses to evict an existing session.

```sh
lms server start --port 1234
python -m bench doctor
python -m bench smoke
```

- To check just one file, add `--model A` to either command. Smoke checks skip missing or mismatched files, test the remaining ready configurations, and exit nonzero on any blocked or failed check.
- Override `--models-dir` (default `~/.lmstudio/models`), `--lms`, `--port`, or `--out` as needed. The models directory should contain the publisher folder shown by `lms ls --json`. For authenticated local HTTP requests set `LM_API_TOKEN` in the environment.
- Each command writes a local `runs/<run-id>/manifest.json` with environment details. Keep these records private until reviewed. A new check hashes the weights again, which can take several seconds.
- If loading fails, inspect the estimate, compare the path and quantization in `lms ls --json` with the pinned file, then check `lms ps --json`. A missing worker or ambiguous process match fails the test to avoid recording unrelated memory.

## Run Quick

```sh
python -m bench run --preset quick
```

Quick runs E1 (extraction), R1 (compensation arithmetic) and T2 (tool selection) once on each model. The CLI shuffles the selected IDs once per round and shares that order across configurations. Each model receives a separate warm-up. Quick has only one response per case and configuration, so it does not estimate repeatability or P95 latency.

If you interrupt the run with Ctrl+C, resume with the same arguments and output directory.

```sh
python -m bench run --preset quick --resume
```

The latest matching plan is selected by dataset hash, case order, model pins, grading version and inference settings. A changed plan starts a new run. Resuming a complete run rebuilds its summary without sending requests. Keep one active process per run. A request interrupted before it was saved may be sent again.

Each run has a private directory under `runs/` by default.

| File | Contents |
| --- | --- |
| `manifest.json` | Frozen schedule, environment checks, model loads, warm-ups and completion counts |
| `requests.jsonl` | One record per attempt, including output text, grade, streaming statistics and RSS samples for completed responses |
| `summary.csv` | One row per model with counts, accuracy and medians of first visible text latency, total latency, TPS, end-to-end TPS and per-request peak RSS |

A timeout or interrupted stream gets at most one retry. Only the terminal outcome counts. Incorrect answers remain in timing samples. Accuracy uses planned requests as the denominator. A nonzero exit code indicates an execution or validation failure. A valid run can score below 100%.

### Read the smoke summary

Each smoke run prints results as models finish, then shows a comparison table and writes `summary.csv` next to `manifest.json`. Both displays and the CSV use the measured request only.

| CLI column | CSV field | Meaning |
| --- | --- | --- |
| TPS | `tokens_per_second` | LM Studio's reported generation rate in tokens per second |
| E2E TPS | `end_to_end_tokens_per_second` | Output tokens divided by client elapsed seconds, including the wait for first text |

The summary rounds rates to two decimals. Missing rates and unsuccessful measurements show `N/A`. Use the manifest for full precision. The short `OK` reply checks instrumentation and can produce noisy rates.

### Read a smoke record

The runner loads one model at a time with a 4,096-token context, one prediction slot, and speculative decoding disabled. It sends independent text prompts with reasoning off, temperature 0, repeat penalty 1.0 and a 128-token output limit. Each measured reply must be `OK`. The runner unloads only the instance it created.

In each model record, compare `measurement.first_text_ms` with `measurement.stats.time_to_first_token_seconds` after converting units. The client clock includes delivery of the first visible text. The server measures its own first token. The trace ends at `chat.end`. The process RSS samples cover the measured request, with a 100 ms sampling interval plus both endpoints. Short peaks and some Metal allocations may be missed. The runtime settings record exposed worker flags. In particular, a large GPU layer flag is a requested upper bound. The actual number of layers on the GPU can be smaller. Unavailable settings and stop reasons are recorded as null. One short reply per model cannot establish a performance ranking.

## Verification

The four smoke checks passed on an Apple M5 with 24 GB of unified memory, LM Studio 0.4.26+4 and the Metal llama.cpp runtime 2.86.1. All four used the same prompt and returned `OK`. Each instance was unloaded after the check. Latency comparisons require the repeated measurements planned below.

The first built-in Quick run completed all 12 unique requests after an intentional interruption at 2/12 and a resume. All four configurations passed E1 and R1. For T2, the three 12B variants proposed the right tool and job IDs but added an undeclared `comparison_criterion` argument. E4B Q6 passed the strict argument check. This is one tool prompt per configuration. The result cannot establish a model ranking or a quantization effect.

## Benchmark design

The study will use LM Studio with the llama.cpp engine on one machine. Three [Gemma 4 12B IT](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/tree/main) files (Q4_K_M, Q6_K, Q8_0) will isolate the effect of quantization. A fourth configuration, [Gemma 4 E4B IT](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/main) Q6_K, will test a different question. At roughly 7 GB per file, how does E4B Q6 compare with 12B Q4 in memory use, responsiveness, and accuracy?

| Preset | Built-in questions | Repeats per configuration | Requests across four configurations |
| --- | ---: | ---: | ---: |
| Quick | 3 | 1 | 12 |
| Standard (default) | 8 | 3 | 96 |
| Full | 12 | 5 | 240 |

Omitting `--preset` selects Standard. Use `--dry-run` to check the workload before running it. Quick is the live acceptance target for Phase 2. Extended reporting for repeated measurements is planned for Phase 3. Five identical wrong answers would score 100% agreement and 0% accuracy.

The optional sampling comparison (80 requests at temperature 0.7) and multi-step evaluation (48 tasks) will run separately.

## Question format

The [built-in set](datasets/builtin.jsonl) has three questions each on extraction, reasoning, tool selection, and error handling. The `--dataset` option replaces the built-in set and uses every row in a custom UTF-8 JSONL file. The preset controls how often each row runs. The [two-row example](examples/custom.jsonl) gives 8, 24, or 40 requests.

Each row contains a unique `id`, a `category`, a `prompt`, a `grader` (`exact`, `numeric`, `json`, or `tool_call`), and an `expected` answer. Only the prompt and a fixed system instruction are sent as model input. Tool selection questions score a proposed JSON action without executing it.

```json
{"id":"C1","category":"math","prompt":"Return only the sum of 7 and 8.","grader":"numeric","expected":15}
```

Put one object per line in a UTF-8 file. Keep personal data sets in the ignored `datasets/local/` directory. Run `python -m bench run --preset quick --dataset examples/custom.jsonl` to use both sample questions on every model.

| Grader | Rule |
| --- | --- |
| `exact` | Match text after trimming surrounding whitespace. Case matters. |
| `numeric` | Compare finite JSON numbers by value. Units, booleans and quoted numbers fail. |
| `json` | Match all fields, types and array positions. Object key order and JSON formatting may differ. |
| `tool_call` | Require exactly a nonempty `tool` name and an `arguments` object. Match both against the answer key. |

The JSON graders reject duplicate keys, Markdown fences and extra commentary. Invalid data files fail before any model is loaded. Model formatting errors count as wrong answers and are never retried.

## Example recovery task

A user asks which of two fictional jobs requires fewer days in the office. In the normal scenario, J101 requires two days and J205 requires none. The expected choice is J205.

In the recovery scenario, the tool returns `JOB_NOT_FOUND` for J205. The assistant should ask for a correction. The simulated user supplies J206, which requires five days in the office. The assistant must retrieve that record and change its recommendation to J101. The scorer will check the retrieved evidence as well as the final choice.

## Planned releases

- **v0.1.0** — Run a local inference benchmark or rebuild a sample report without installing a model server. The release will include installation instructions, a small example dataset, and a description of the measurement limits.
- **v0.2.0** — Replay multi-step tasks with missing information, invalid IDs, and tool timeouts. The evaluation will report task completion, recovery, tool selection, step counts, and resource use.

Model weights will be downloaded separately from their publishers. The experiment uses synthetic job listings and scripted user replies.
