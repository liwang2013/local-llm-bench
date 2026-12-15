# Architecture and methodology

1. [Catalog](../bench/catalog.py) checks the byte count and SHA-256 of each pinned GGUF.
   The LM Studio inventory resolves the exact model and quantization to a unique key.
2. [Dataset](../bench/dataset.py) validates cases before model loading.
   [Plan](../bench/plan.py) freezes the workload, order, repeats and generation settings.
3. [Studio](../bench/studio.py) estimates memory, loads one configuration, verifies
   effective settings and unloads the instance. [Runner](../bench/runner.py) warms up
   each load and estimates remaining wall time from requests and model switches.
4. [Transport](../bench/stream.py) reads SSE events through `chat.end`.
   [Memory sampling](../bench/memory.py) observes the worker that mapped the verified
   file. [Grading](../bench/grading.py) scores the complete reply locally.
5. [Journal](../bench/journal.py) records attempts and recovers by unique request key.
   [Report](../bench/report.py) rebuilds metrics, matched comparisons and charts from disk.
   The [reviewed Quick example](../examples/sample-run/README.md) provides a portable run.

## Controlled conditions

Use one model and one prediction slot at a time, a 4,096-token context, a 128-token generation
limit, temperature 0, repeat penalty 1.0, text input, speculative decoding disabled and
reasoning off. Run the same case text in the same order for all configurations in a round.
Rotate configuration order between rounds. The sampling experiment uses temperature 0.7
with the other generation settings held fixed. The native chat API request body does not
document an explicit sampling seed. Cache and runtime settings are recorded where exposed.

## Metrics and comparisons

Correctness divides by planned requests. A response can be complete and score zero. A transport
failure and its retry remain separate in the attempt log. Only the terminal result enters
accuracy. A local file lock admits one journal writer. A request interrupted before its
result is persisted may be sent again. Recovery skips saved terminal outcomes.

The client measures elapsed time and time to the first visible text.
Generation TPS comes from the server. End-to-end TPS divides output tokens by client time.
RSS peaks use 100 ms worker sampling plus endpoints. Worker RSS may miss device allocations.
Stop reasons were unavailable in the measured Full run.

Agreement compares normalized JSON or original text for unparseable JSON. It averages
comparable questions equally. Paired comparisons join observations by question and round.
The three 12B variants share a model revision. Comparisons with E4B also change architecture
and capacity. Five repeats on each of 12 distinct questions provide 60 observations per
configuration, clustered by question.

## Weight provenance

The model cards label the [Gemma 4 12B IT GGUF](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF)
and [Gemma 4 E4B IT GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) repositories
Apache-2.0. Exact source revisions and hashes are in [configs/models.yaml](../configs/models.yaml).
Obtain the weights from their sources.
