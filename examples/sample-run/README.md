# Reviewed Quick example

This is an extract of 12 measured requests from the built-in Quick run on an Apple M5 with
24 GiB unified memory, LM Studio 0.4.26+4 and llama.cpp/Metal 2.86.1. The experiment used
fictional jobs. It scored 9/12 correct and recorded no transport failures. The three 12B
models each proposed an undeclared additional argument in T2.

The extract retains scores, complete reviewed replies, timing and the recorded RSS values.
It omits instance identifiers, absolute paths, process IDs, runtime inventory, wall-clock
timestamps and stream events. The example run ID identifies this extract.

Run from the repository root after installation.

```sh
python -m bench report --run-dir examples/sample-run --out reports/sample
diff examples/sample-run/expected-summary.csv reports/sample/summary.csv
```
