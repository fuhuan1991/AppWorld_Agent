from uuid import uuid4

from appworld import AppWorld
from appworld.evaluator import TestTracker


class Environment:
    """Manage one AppWorld task and its active run."""

    def __init__(self, task_id: str, remote_apis_url: str) -> None:
        """Start a run for the given task using the specified API server."""
        self.task_id = task_id
        self.remote_apis_url = remote_apis_url
        self._world: AppWorld | None = self._create_world()

    def _create_world(self) -> AppWorld:
        """Create a fresh run with its own output directory."""
        return AppWorld(
            task_id=self.task_id,
            remote_apis_url=self.remote_apis_url,
            experiment_name=f"run-{uuid4().hex}",
        )

    @property
    def world(self) -> AppWorld:
        """Return the active AppWorld instance."""
        if self._world is None:
            raise RuntimeError("The environment is closed.")
        return self._world

    def get_instruction(self) -> str:
        """Return the instruction for the current task."""
        return self.world.task.instruction

    def evaluate(self) -> TestTracker:
        """Save the current task state and return the official evaluation."""
        world = self.world
        world._save_state(world.output_db_home_path_on_disk)
        world.save_logs()
        return world.evaluate()

    def reset(self) -> None:
        """Start a fresh run of the same task from its initial state."""
        self.close()
        self._world = self._create_world()

    def close(self) -> None:
        """Release the resources held by the active run."""
        if self._world is not None:
            self._world.close()
            self._world = None
