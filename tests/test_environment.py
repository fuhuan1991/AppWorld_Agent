from types import SimpleNamespace
from unittest.mock import ANY, call, patch, sentinel

import pytest

from appworld_agent.environment.environment import Environment


TASK_ID = "example-task"
API_URL = "http://127.0.0.1:9000"


@pytest.fixture
def appworld():
    with patch("appworld_agent.environment.environment.AppWorld", autospec=True) as factory:
        yield factory


def test_init_creates_world_for_requested_task(appworld):
    env = Environment(TASK_ID, API_URL)

    appworld.assert_called_once_with(
        task_id=TASK_ID, remote_apis_url=API_URL, experiment_name=ANY
    )
    assert env.world is appworld.return_value


def test_get_instruction_returns_task_instruction(appworld):
    appworld.return_value.task = SimpleNamespace(instruction="Find the next song.")
    env = Environment(TASK_ID, API_URL)

    assert env.get_instruction() == "Find the next song."


def test_evaluate_saves_state_and_logs_before_scoring(appworld):
    world = appworld.return_value
    world.output_db_home_path_on_disk = "run/tasks/example-task/dbs"
    env = Environment(TASK_ID, API_URL)

    result = env.evaluate()

    assert world.method_calls == [
        call._save_state("run/tasks/example-task/dbs"),
        call.save_logs(),
        call.evaluate(),
    ]
    assert result is world.evaluate.return_value


def test_evaluate_propagates_save_failure_and_skips_scoring(appworld):
    world = appworld.return_value
    world.output_db_home_path_on_disk = "run/tasks/example-task/dbs"
    world._save_state.side_effect = OSError("Unable to save task state")
    env = Environment(TASK_ID, API_URL)

    with pytest.raises(OSError, match="Unable to save task state"):
        env.evaluate()

    world.evaluate.assert_not_called()


def test_reset_closes_old_world_before_starting_fresh_run(appworld):
    env = Environment(TASK_ID, API_URL)
    old_world = env.world
    initial_name = appworld.call_args.kwargs["experiment_name"]

    def start_new_run(*, task_id, remote_apis_url, experiment_name):
        old_world.close.assert_called_once_with()
        assert task_id == TASK_ID
        assert remote_apis_url == API_URL
        assert experiment_name != initial_name
        return sentinel.new_world

    appworld.side_effect = start_new_run
    env.reset()

    assert appworld.call_count == 2
    assert env.world is sentinel.new_world


def test_close_releases_world_once_and_blocks_access(appworld):
    env = Environment(TASK_ID, API_URL)

    env.close()
    env.close()

    appworld.return_value.close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="environment is closed"):
        _ = env.world
