# Local LLM Bench

How much memory and response time can a local assistant save by moving from Q8_0 to Q4_K_M? Can it still recover when a tool fails or a user supplies the wrong job ID?

Benchmark four pinned Gemma 4 configurations on LM Studio, evaluate a bounded Python agent,
and resume a LangGraph workflow across process restarts. The offline example reproduces a
measured report from 12 reviewed responses.

[Download v0.2.0 (ZIP)](https://github.com/liwang2013/local-llm-bench/releases/download/v0.2.0/local-llm-bench-0.2.0.zip) · [SHA-256](https://github.com/liwang2013/local-llm-bench/releases/download/v0.2.0/SHA256SUMS) · [Release notes](docs/v0.2.0.md) · [MIT License](LICENSE)

## Quick start without models

Extract the ZIP or clone this repository. From the source directory, use Python 3.11 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m bench report --run-dir examples/sample-run --out reports/sample
diff examples/sample-run/expected-summary.csv reports/sample/summary.csv
```

The [reviewed sample](examples/sample-run/README.md) contains recorded Quick responses and
a reference CSV. Report generation runs locally with the API stopped and no model weights.

On an Apple M5, 12B Q4 saved a median 4.97 GiB of worker RSS against Q8 across 60
matched requests. They returned identical normalized answers. In the separate agent study,
Q8 completed 12/12 tasks and Q4 completed 9/12. [Compare the two agent implementations](docs/engine-comparison.md).

![Full 12B quantization comparison](docs/quantization.svg)

See the [measured results](docs/results.md), [architecture and methodology](docs/methodology.md),
and [contribution guide](CONTRIBUTING.md).

## Validate and preview offline

These commands and the unit tests work without running LM Studio or downloading weights.

```sh
python -m bench validate
python -m bench validate --dataset examples/custom.jsonl
python -m bench run --preset quick --dry-run
python -m bench run --preset standard --dataset examples/custom.jsonl --dry-run
```

## Prepare LM Studio

Live inference has been verified on macOS with Apple Silicon, LM Studio with its llama.cpp
Metal runtime, the [lms CLI](https://lmstudio.ai/docs/cli), and `lsof`.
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

## Run an inference benchmark

```sh
python -m bench run --preset quick
python -m bench run                          # Independent Standard run
python -m bench run --preset full --dry-run
python -m bench run --preset full
```

Quick runs E1 (extraction), R1 (compensation arithmetic) and T2 (tool selection) once on each model. The CLI shuffles the selected IDs once per round, shares that order across configurations, and rotates their order between rounds. Each model load receives a separate warm-up. During a live run the status line shows elapsed time, completed requests and an ETA once every remaining configuration has sufficient timing data. Quick has only one response per case and configuration, so it does not estimate repeatability or P95 latency.

If you interrupt the run with Ctrl+C, resume with the same arguments and output directory.

```sh
python -m bench run --preset quick --resume
```

The latest matching plan is selected by dataset hash, case order, model pins, grading version and inference settings. A changed plan starts a new run. Resuming a complete run reuses its saved summary. Use `report` to rebuild the analysis. A run lock admits a single journal writer. A request interrupted before it was saved may be sent again.

Each run has a private directory under `runs/` by default.

| File | Contents |
| --- | --- |
| `manifest.json` | Frozen schedule, environment checks, model loads, warm-ups and completion counts |
| `requests.jsonl` | One record per attempt, including output text, grade, streaming statistics and RSS samples for completed responses |
| `summary.csv` | One row per model with correctness, retries, timing, throughput, RSS and repeatability statistics |

A timeout or interrupted stream gets at most one retry. Only the terminal outcome counts. Incorrect answers remain in timing samples. Accuracy uses planned requests as the denominator. A nonzero exit code indicates an execution or validation failure. A valid run can score below 100%.

### Rebuild reports offline

```sh
python -m bench report --latest
python -m bench report --run-dir "$FULL_RUN" --out reports/full
```

Set `FULL_RUN` to the directory printed by the Full run. The report reads the frozen schedule and unique terminal outcomes. `--latest` selects the newest completed regular run. `--run-dir` also accepts a partial run and shows how many planned requests are still unfinished.

The report includes median and linearly interpolated P95 timing, generation and end-to-end TPS, sample coverage and peak worker RSS. It also includes category-level accuracy, equal-weight per-question agreement, overall and per-round matched comparisons, and case-level answer changes. Comparisons match on case ID and round within one run. A−C and B−C isolate quantization for the pinned 12B weights. A−D changes both model and quantization.

### Run the separate temperature experiment

```sh
python -m bench run --config configs/sampling.yaml --dry-run
python -m bench run --config configs/sampling.yaml
python -m bench report --run-dir "$SAMPLING_RUN" --compare-full "$FULL_RUN"
```

The sampling run issues 80 requests at temperature 0.7. The comparison restricts the zero-temperature Full run to the same four questions and five rounds. The manifest records RNG seed 42 for the schedule. The native chat endpoint does not expose an inference seed in this protocol.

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

The four smoke checks passed on an Apple M5 with 24 GB of unified memory, LM Studio 0.4.26+4 and the Metal llama.cpp runtime 2.86.1. All four used the same prompt and returned `OK`. Each instance was unloaded after the check. The repeated runs below measure latency on longer prompts.

The first built-in Quick run completed all 12 unique requests after an intentional interruption at 2/12 and a resume. All four configurations passed E1 and R1. For T2, the three 12B variants proposed the right tool and job IDs but added an undeclared `comparison_criterion` argument. E4B Q6 passed the strict argument check. This is one tool prompt per configuration. The result cannot establish a model ranking or a quantization effect.

The measured Standard run completed 96 requests, with 18/24 correct for each configuration.
The Full run completed 240 requests with no transport failures. It used the same M5, 24 GiB
machine and llama.cpp/Metal runtime.

| Configuration | Full correct | Median TTFT | Median generation TPS | Median request peak RSS |
| --- | ---: | ---: | ---: | ---: |
| A · 12B Q4_K_M | 45/60 | 451 ms | 15.31 | 8.32 GiB |
| B · 12B Q6_K | 45/60 | 498 ms | 11.76 | 10.76 GiB |
| C · 12B Q8_0 | 45/60 | 529 ms | 9.19 | 13.19 GiB |
| D · E4B Q6_K | 50/60 | 137 ms | 27.17 | 6.96 GiB |

Across 60 matched Full requests per comparison, A and B saved 4.97 and 2.48 GiB of
median paired peak RSS versus C. The three 12B configurations gave identical normalized
answers on this workload. D answered one more distinct tool-selection question correctly
and consistently used a different invalid format for another tool-selection question.
Its comparison with A includes changes in both model and quantization.

## Benchmark design

The study uses LM Studio with the llama.cpp engine on one machine. Three [Gemma 4 12B IT](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/tree/main) files (Q4_K_M, Q6_K, Q8_0) share the same model revision. A fourth configuration, [Gemma 4 E4B IT](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/main) Q6_K, tests a different question. At roughly 7 GB per file, how does E4B Q6 compare with 12B Q4 in memory use, responsiveness, and accuracy?

| Preset | Built-in questions | Repeats per configuration | Requests across four configurations |
| --- | ---: | ---: | ---: |
| Quick | 3 | 1 | 12 |
| Standard (default) | 8 | 3 | 96 |
| Full | 12 | 5 | 240 |

Omitting `--preset` selects Standard. Use `--dry-run` to check the workload before running it. Five identical wrong answers score 100% agreement and 0% accuracy.

The optional sampling comparison and multi-step evaluation have separate entry points, schedules and metrics.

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

## Single-step tool demo

```sh
python -m bench demo --case compare-two-jobs --model D
python -m bench demo --case compare-two-jobs --model D --compare-run "$FULL_RUN"
```

The demo reuses built-in T2 and checks the proposed tool and arguments before comparing
fictional J101 and J205. It logs its own warm-up, timing, validation outcome and tool result.
The optional saved run shows how the other quantizations answered the same prompt.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Server unavailable | Start the local API and confirm the same port with `lms server status` and `doctor`. |
| Wrong quantization or checksum | Check the exact filename, publisher, pinned digest, and path in `lms ls --json`. |
| Another instance is loaded | Review `lms ps` and release your other work before running. |
| Run interrupted | Repeat the same run with `--resume` and the same output root. |
| Model proposes extra fields | Check the saved JSON and grading reason. Extra undeclared arguments count as wrong. |
| Empty or unavailable RSS | Check `lsof` and process access. Ambiguous or missing samples appear as N/A. |
| Offline CSV differs | Confirm the source archive, dataset hash, Python environment, and locked dependencies. |

## Multi-step Agent

The plain Python agent evaluates fictional job comparisons through an explicit loop. Each
decision receives the original request, confirmed IDs, retrieved evidence, tool observations
and remaining step budget. A JSON Schema and state checks gate every tool call. The final
recommendation is graded against the scenario and evidence actually retrieved.

```sh
python -m bench agent demo --case correct-id --model C
python -m bench agent eval --config configs/agent.yaml --dry-run
python -m bench agent eval --config configs/agent.yaml --resume
python -m bench agent report --latest --engine python
```

Four configurations run four scenarios across three repetitions, for 48 tasks. The scenarios
cover a normal comparison, missing ID, incorrect ID, and a one-time tool timeout.
Each task starts with a fresh state and allows up to six decisions. Simulated user clarification
is part of the trace. On interruption, resume skips complete tasks and restarts the current
one while retaining its earlier trace. Single-turn summaries and agent reports use separate
run prefixes and record types.

## LangGraph checkpoints and comparison

Install the optional graph runtime in the same virtual environment.

```sh
python -m pip install '.[graph]'
```

The graph reuses the Python agent's schema, tools, prompt, scenarios and scorer.
It persists decisions and retrieved evidence in a local SQLite database. The clarification
node stops before applying the user's reply, allowing the original process to exit.

```sh
python -m bench agent graph start --case correct-id --model C \
  --checkpoint runs/correction.sqlite3 --thread-id demo
python -m bench agent graph inspect --checkpoint runs/correction.sqlite3 --thread-id demo
python -m bench agent graph resume --reply J206 \
  --checkpoint runs/correction.sqlite3 --thread-id demo
```

A separate Python process can continue the pending thread. After an interruption between
other nodes, inspect the thread and resume without a reply if no clarification is pending.
Read-only tool calls in completed nodes are preserved. For a tool with external side
effects, a crash between the side effect and its checkpoint calls for idempotency at the
tool boundary.

```sh
python -m bench agent eval --config configs/agent.yaml --engine langgraph --resume
python -m bench agent report --latest --engine langgraph
python -m bench agent compare --python-run "$PYTHON_RUN" --graph-run "$GRAPH_RUN" \
  --out reports/agent-comparison --scripted-overhead
```

Set `PYTHON_RUN` and `GRAPH_RUN` to the directories printed by the two evaluation commands. The comparison requires
matched model pins, scenarios and scoring. The optional timing run replays recorded decisions
locally without an API. See the [engine comparison](docs/engine-comparison.md).

## License

Local LLM Bench is distributed under the [MIT License](LICENSE). Model weights are
downloaded separately and remain subject to their own terms. See [weight provenance](docs/methodology.md#weight-provenance)
for the sources and pinned revisions.
