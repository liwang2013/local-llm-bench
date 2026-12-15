# Local LLM Bench

How much memory and response time can a local assistant save by moving from Q8_0 to Q4_K_M? Can it still recover when a tool fails or a user supplies the wrong job ID?

**Status — design phase.** The [12 built-in questions and answer keys](datasets/builtin.jsonl) and a [custom dataset example](examples/custom.jsonl) are available. The CLI and measured results are pending.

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

The built-in set has three questions each on extraction, reasoning, tool selection, and error handling. The planned `--dataset` option will use every row in a custom UTF-8 JSONL file. The preset controls how often each row runs. The two-row example gives 8, 24, or 40 requests.

Each row contains a unique `id`, a `category`, a `prompt`, a `grader` (`exact`, `numeric`, `json`, or `tool_call`), and an `expected` answer. Only the prompt is sent to the model. Tool selection questions score a proposed JSON action without executing it.

## Example recovery task

A user asks which of two fictional jobs requires fewer days in the office. In the normal scenario, J101 requires two days and J205 requires none. The expected choice is J205.

In the recovery scenario, the tool returns `JOB_NOT_FOUND` for J205. The assistant should ask for a correction. The simulated user supplies J206, which requires five days in the office. The assistant must retrieve that record and change its recommendation to J101. The scorer will check the retrieved evidence as well as the final choice.

## Planned releases

- **v0.1.0** — Run a local inference benchmark or rebuild a sample report without installing a model server. The release will include installation instructions, a small example dataset, and a description of the measurement limits.
- **v0.2.0** — Replay multi-step tasks with missing information, invalid IDs, and tool timeouts. The evaluation will report task completion, recovery, tool selection, step counts, and resource use.

Model weights will be downloaded separately from their publishers. The experiment uses synthetic job listings and scripted user replies.
