# Contributing

Use Python 3.11 or later and install the pinned environment from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps .
python -m unittest discover -v
python -m bench report --run-dir examples/sample-run --out reports/sample
diff examples/sample-run/expected-summary.csv reports/sample/summary.csv
```

Keep offline tests reproducible with synthetic inputs or reviewed public records. For report
changes, update the expected CSV after checking formulas and compatibility against the
underlying data. Version changed model prompts, weights, and grading rules and start a new
run. Describe changed behavior and include verification commands in pull requests.

Report live issues with the preset, model label, LM Studio and runtime versions, and the
smallest reproduction. Keep credentials, weights, absolute paths, personal inputs, and
unreviewed run records out of issues and commits.

For LangGraph changes, install both locked dependency sets with
`python -m pip install -r requirements-graph.lock` and run the graph checkpoint tests.
