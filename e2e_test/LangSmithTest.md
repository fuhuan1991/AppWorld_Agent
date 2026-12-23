# Run an AppWorld test with LangSmith

Set `OPENAI_API_KEY` and `LANGSMITH_API_KEY` in `appworld_agent/agent/secrets.toml` or in the environment of the terminal that runs the tests.

## Start AppWorld

Run these commands in **both terminals** so the server and the runner use the same task data.

```sh
cd /Users/huanfu/VSCode_workspace/AppWorld_Agent
export APPWORLD_ROOT="$PWD/.venv/share/appworld"
```

In **terminal A**, start the API server and leave it running.

```sh
.venv/bin/appworld serve apis --root "$APPWORLD_ROOT" --port 9000
```

## Run one task

In **terminal B**, pass the task ID to the runner.

```sh
.venv/bin/python -m e2e_test.runner b119b1f_2
```

### Compare keyword search modes

Manage all feature flags in [feature_flags.toml](../appworld_agent/feature_flags.toml). Keyword search defaults to `false`. The runner ignores the old `KEY_WORD_TOOL_SERCH` environment variable.

```toml
KEY_WORD_TOOL_SERCH = false
```

Run the command below in **terminal B**, change the flag to `true`, save the file and run the command again. The runner reads the flags once at the start of each task and shares them with the recorder and toolbox. Changes apply to the next task and leave the current task unchanged. The API server can stay running.

```sh
.venv/bin/python -m e2e_test.runner 09ac073_1
```

Each `run.json` records all active settings under `feature_flags`. Check `feature_flags.KEY_WORD_TOOL_SERCH` and compare the evaluation result, turn count and `metrics.input_tokens`. Each `tool_search` decision counts as one turn even when it contains several queries.

## Run a task list

Edit [tasks.json](tasks.json). Add one object per task, in the order you want to run them.

```json
[
  {
    "task_id": "b119b1f_1",
    "instruction": "Keep going to the previous song on Spotify until you reach a song by Luna Starlight."
  },
  {
    "task_id": "b119b1f_2",
    "instruction": "Keep going to the next song on Spotify until you reach a song by Lily Moon."
  }
]
```

Copy the full `instruction` from `$APPWORLD_ROOT/data/tasks/<task_id>/specs.json`. You can omit this field for long instructions. The runner loads the official instruction from AppWorld by `task_id`.

In **terminal B**, run the default list with the command below. To use another list, add `--tasks-file path/to/tasks.json`.

```sh
.venv/bin/python -m e2e_test.runner
```

## Inspect the results

The terminal prints the task's trace ID and local directory under
`appworld_agent/records/<batch>/<task_id>/<trace_id>/`. Each task run has its own trace directory.

- `batch0` holds runs with keyword tool search disabled, including runs from before the feature existed.
- `batch1` holds runs with keyword tool search enabled, even if the agent never calls `tool_search`.

The `batch_id` in `run.json` identifies one runner invocation. Tasks in that invocation share this ID even when the search setting changes between tasks.

- Open `run.json` for the answer, AppWorld evaluation, elapsed time, token totals, estimated USD cost and path to the AppWorld output files. The final status is `passed`, `failed` (an evaluation failed), or `error` (execution raised an exception). A run left at `started` has no final result.
- Open `turns/0001.json` for the initial state. Each numbered file contains that turn's model inputs, original model output, decision, tool request and response, state updates, and any error. The recorder saves progress before the model returns, so an interrupted turn can still be inspected.
- Cost estimates use provider token counts and the dated rates in [pricing.toml](pricing.toml). An unknown rate or missing billing information produces a JSON `null`. Each call retains the usage details the provider returned.

In LangSmith, open the project printed by the runner (default `appworld-agent-e2e`) and select the matching trace ID.

- **LLM input and output** — Expand an `assessment` node and select `ChatOpenAI`. Inspect **Inputs** for the prompt and **Outputs → tool_calls** for the model's decision.
- **State changes** — Compare a node's **Outputs** with the next node's **Inputs** to see the updated plan and message history.
- **Task result** — Open the root run's **Outputs** and check `evaluation.success`.
