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

The terminal prints each task's status and trace ID. In LangSmith, open the project printed by the runner (default `appworld-agent-e2e`) and select the task's trace.

- **LLM input and output** — Expand an `assessment` node and select `ChatOpenAI`. Inspect **Inputs** for the prompt and **Outputs → tool_calls** for the model's decision.
- **State changes** — Compare a node's **Outputs** with the next node's **Inputs** to see the updated plan and message history.
- **Task result** — Open the root run's **Outputs** and check `evaluation.success`.
