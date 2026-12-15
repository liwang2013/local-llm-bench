# Plain Python and LangGraph

| Area | Plain Python | LangGraph |
| --- | --- | --- |
| Control flow | A synchronous loop chooses, validates and applies actions. | A StateGraph routes each decision to execution, clarification or grading. |
| State | A task dictionary and append-only step trace show decisions and evidence. | The same task is available in thread snapshots, with pending nodes and interruption data. |
| Recovery | Evaluation resumes from the journal at task boundaries. | Interactive workflows resume from a SQLite checkpoint. The evaluation runner still resumes at task boundaries for comparable timing. |
| Debugging | Step through one Python loop or replay the recorded decision strings. | Inspect the persisted thread to see the next node, saved decisions and evidence. |
| Testing | Script model output and assert transitions, task scores and task-level resume. | Reuse transition tests and verify SQLite state across isolated process exits and resumes. |
| Dependencies | Python, JSON Schema and the shared inference stack. | Optional LangGraph and SQLite checkpointer plus their dependencies. |

The graph checkpoints completed decisions before the tool or clarification node runs.
Clarification has no tool side effect ahead of the framework interrupt call. Resuming
re-enters the clarification node and consumes the reply. Earlier checkpointed tool nodes
remain completed. A process failure between an external side effect and a durable
checkpoint can still repeat that side effect, so production write tools need their own
idempotency key.

Choose the plain loop for a small, bounded workflow where restarting a task is cheap.
Choose the graph when pausing between requests, retaining progress across process restarts,
or inspecting the next node is a product requirement. Both engines use the same local,
read-only tools and do not need a hosted tracing service.

The validation procedure and interruption semantics follow the
[LangGraph persistence guide](https://docs.langchain.com/oss/python/langgraph/persistence)
and [interrupt documentation](https://docs.langchain.com/oss/python/langgraph/interrupts).

## Measured results

The two independent runs used an Apple M5 with 24 GiB unified memory, LM Studio 0.4.26+4
and llama.cpp/Metal 2.86.1. Each used the same four configurations, four scenarios and three
rounds. The [Python](python-agents.csv) and [LangGraph](langgraph-agents.csv) results each
contain 48 tasks and 198 model requests. All 48 pairs matched step for step on prompt hashes,
model reply text and observations. Both engines completed 33 tasks successfully and recovered
from 12 of the 24 injected faults. All 15 failures exhausted the six-step limit.

| Configuration | Success in each engine | Contextual tool accuracy | Recovery | Python median task time | Graph median task time | Paired median time difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 12B Q4 | 9/12 | 21/27 | 3/6 | 11.81 s | 11.89 s | +77 ms |
| B · 12B Q6 | 9/12 | 21/36 | 3/6 | 12.23 s | 12.36 s | +206 ms |
| C · 12B Q8 | 12/12 | 24/30 | 6/6 | 13.20 s | 13.27 s | −80 ms |
| D · E4B Q6 | 3/12 | 15/57 | 0/6 | 4.77 s | 4.72 s | −16 ms |

The [matched comparison](comparison.csv) uses graph minus Python per pair. Across all 48
pairs the median difference was −8.27 ms. Live time includes model runtime variation, and
the two batches ran sequentially. RSS samples cover only the inference worker. The four
synthetic scenarios limit how far these observations generalize.

### What counts as a correct tool call?

A named tool proposal enters the denominator, including proposals with invalid parameters.
The original validation metric (`tool_accuracy`) counts 96/150 calls that passed the schema
and state gates. The added offline measure (`contextual_tool_accuracy`) counts 81/150 calls
that could retrieve needed evidence or clarify an outstanding field. Twelve calls requested a
job already reported missing and three read only facts already obtained. A valid initial read
that encounters a fault and a retry following a timeout both qualify. Malformed JSON without a
parsed action consumes one decision and appears in the invalid action count. The recorded task
grades are independent of this diagnostic.

### Measured scheduler cost with recorded responses

The [offline timing experiment](scripted-overhead.csv) replays one recorded successful
response sequence per scenario, alternates execution order, and excludes one warm-up per
engine. Each scenario has 20 paired trials. The graph path creates a graph and opens its
SQLite checkpointer for each task, with synchronous persistence and a simulated user reply.
Both implementations omit model calls, RSS sampling and JSONL trace writes in this experiment.

| Scenario | Python median | Graph median | Median paired difference |
| --- | ---: | ---: | ---: |
| Normal comparison | 0.082 ms | 4.716 ms | +4.629 ms |
| Missing ID | 0.086 ms | 5.267 ms | +5.187 ms |
| One timeout | 0.110 ms | 5.661 ms | +5.539 ms |
| Corrected ID | 0.145 ms | 7.136 ms | +6.985 ms |

### A real correction after a restart

In the live Q8 run, the first comparison and a second lookup both returned
`JOB_NOT_FOUND` for J205. The model then supplied `J205` as the clarification field,
which failed schema validation. Its next proposal requested `corrected_job_id`. The
process exited while the clarification was pending. A separate inspection process saw the
saved three observations. The resume process supplied J206, retrieved two and five office
days for J101 and J206 respectively, and recommended J101 at step six. The initial observations
appear exactly once. A [separate subprocess test](../tests/test_graph_agent.py) also checks
that a previously successful lookup is never called again on resume.
