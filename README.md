# Local LLM Bench

How much memory and response time can a local assistant save by moving from Q8_0 to Q4_K_M? Can it still recover when a tool fails or a user supplies the wrong job ID?

**Status — design phase.** This repository describes the planned experiments. The CLI, sample runs, and measured results are still in development.

## What the benchmark will measure

The first study will run Qwen2.5-Instruct (1.5B and 7B) through Ollama and LM Studio on one machine. Each runtime will load the same GGUF file for a given model size and quantization. The client will send identical rendered prompts and record the model file hash, runtime version, and generation settings.

| Experiment | Design | Unit of analysis |
| --- | --- | --- |
| Pilot | 1.5B, two quantizations, two runtimes, four tool prompts, two repeats | 32 requests to test logging and resumption |
| Inference | Two sizes, two quantizations, two runtimes, 12 prompts, five repeats | 480 requests at temperature 0 |
| Sampling | 1.5B, both quantizations and runtimes, four tool prompts, five repeats | 80 requests at temperature 0.7 |
| Agent reliability | 7B, both quantizations and runtimes, four scenarios, three repeats | 48 tasks with up to six model decisions each |

The inference report will track time to first visible text, end-to-end latency, visible output tokens per second, and sampled peak process RSS. RSS can miss GPU allocations. Repeated-answer agreement and correctness will be scored separately. Five identical wrong answers would score 100% agreement and 0% accuracy.

## Example recovery task

A user asks which of two fictional jobs requires fewer days in the office. In the normal scenario, J101 requires two days and J205 requires none. The expected choice is J205.

In the recovery scenario, the tool returns `JOB_NOT_FOUND` for J205. The assistant should ask for a correction. The simulated user supplies J206, which requires five days in the office. The assistant must retrieve that record and change its recommendation to J101. The scorer will check the retrieved evidence as well as the final choice.

## Planned releases

- **v0.1.0** — Run a local inference benchmark or rebuild a sample report without installing a model server. The release will include installation instructions, a small example dataset, and a description of the measurement limits.
- **v0.2.0** — Replay multi-step tasks with missing information, invalid IDs, and tool timeouts. The evaluation will report task completion, recovery, tool selection, step counts, and resource use.

Model weights will be downloaded separately from their publishers. The experiment uses synthetic job listings and scripted user replies.
