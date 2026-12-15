# Local LLM Bench

How much memory and response time can a local assistant save by moving from Q8_0 to Q4_K_M? Can it still recover when a tool fails or a user supplies the wrong job ID?

**Phase 1 is available.** Check the local environment and send one warm-up plus one measured prompt to each of four GGUF configurations. This smoke test verifies the measurement pipeline. Repeated benchmarks and agent evaluations are planned.

## Run the smoke test

Use Python 3.11+, macOS on Apple Silicon, LM Studio with its llama.cpp runtime, the [lms CLI](https://lmstudio.ai/docs/cli), and `lsof`. These commands assume a shell in the project root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps .
python -m unittest discover -v
```

The tests run offline after installation. For live inference, download the following files through LM Studio. The [manifest](configs/models.yaml) pins the source revisions, byte counts and SHA-256 digests. Budget about 37 GB for text weights plus space for any extra files LM Studio downloads.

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

- To check just one file, add `--model A` to either command. Full runs skip missing or mismatched files, test the remaining ready configurations, and exit nonzero on any blocked or failed check.
- Override `--models-dir` (default `~/.lmstudio/models`), `--lms`, `--port`, or `--out` as needed. The models directory should contain the publisher folder shown by `lms ls --json`. For authenticated local HTTP requests set `LM_API_TOKEN` in the environment.
- Each command writes a local `runs/<run-id>/manifest.json` with environment details. Keep these records private until reviewed. A new check hashes the weights again, which can take several seconds.
- If loading fails, inspect the estimate, compare the path and quantization in `lms ls --json` with the pinned file, then check `lms ps --json`. A missing worker or ambiguous process match fails the test to avoid recording unrelated memory.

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

## What the benchmark will measure

The study will use LM Studio with the llama.cpp engine on one machine. Three [Gemma 4 12B IT](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/tree/main) files (Q4_K_M, Q6_K, Q8_0) will isolate the effect of quantization. A fourth configuration, [Gemma 4 E4B IT](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/main) Q6_K, will test a different question. At roughly 7 GB per file, how does E4B Q6 compare with 12B Q4 in memory use, responsiveness, and accuracy?

| Planned preset | Built-in questions | Repeats per configuration | Requests across four configurations |
| --- | ---: | ---: | ---: |
| Quick | 3 | 1 | 12 |
| Standard (default) | 8 | 3 | 96 |
| Full | 12 | 5 | 240 |

The inference report will track time to first visible text, end-to-end latency, output tokens per second, and sampled peak process RSS. RSS can miss GPU allocations. Five identical wrong answers would score 100% agreement and 0% accuracy. Quick runs have no repeated answers, so agreement is unavailable.

The optional sampling comparison (80 requests at temperature 0.7) and multi-step evaluation (48 tasks) will run separately.

## Question format

The [built-in set](datasets/builtin.jsonl) has three questions each on extraction, reasoning, tool selection, and error handling. The planned `--dataset` option will use every row in a custom UTF-8 JSONL file. The preset controls how often each row runs. The [two-row example](examples/custom.jsonl) gives 8, 24, or 40 requests.

Each row contains a unique `id`, a `category`, a `prompt`, a `grader` (`exact`, `numeric`, `json`, or `tool_call`), and an `expected` answer. Only the prompt is sent to the model. Tool selection questions score a proposed JSON action without executing it.

## Example recovery task

A user asks which of two fictional jobs requires fewer days in the office. In the normal scenario, J101 requires two days and J205 requires none. The expected choice is J205.

In the recovery scenario, the tool returns `JOB_NOT_FOUND` for J205. The assistant should ask for a correction. The simulated user supplies J206, which requires five days in the office. The assistant must retrieve that record and change its recommendation to J101. The scorer will check the retrieved evidence as well as the final choice.

## Planned releases

- **v0.1.0** — Run a local inference benchmark or rebuild a sample report without installing a model server. The release will include installation instructions, a small example dataset, and a description of the measurement limits.
- **v0.2.0** — Replay multi-step tasks with missing information, invalid IDs, and tool timeouts. The evaluation will report task completion, recovery, tool selection, step counts, and resource use.

Model weights will be downloaded separately from their publishers. The experiment uses synthetic job listings and scripted user replies.
