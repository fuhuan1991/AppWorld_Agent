from copy import deepcopy
from typing import Any

from appworld import AppWorld

from appworld_agent.environment.environment import Environment


class Toolbox:
    """Discover and call tools in the active AppWorld environment."""

    def __init__(self, environment: Environment) -> None:
        self.environment = environment

    def list_apps(self) -> dict[str, str]:
        """Return the available apps and their descriptions."""
        return dict(self.environment.world.task.app_descriptions)

    def list_tools(self, app_name: str) -> list[dict[str, str]]:
        """Return tool names and short descriptions for one app."""
        docs = self.environment.world.task.api_docs[app_name]
        return [
            {"name": f"{app_name}.{api_name}", "description": doc["description"]}
            for api_name, doc in docs.items()
        ]

    def get_tool_description(self, tool_name: str) -> dict[str, Any]:
        """Return the full AppWorld documentation for a tool."""
        world = self.environment.world
        app_name, api_name = self._resolve_tool(world, tool_name)
        doc = world.task.api_docs[app_name][api_name]
        return {"name": tool_name, **deepcopy(doc)}

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Call a documented tool and return its result."""
        world = self.environment.world
        app_name, api_name = self._resolve_tool(world, tool_name)

        # 'raise_on_failure' is an AppWorld client option to suppress API exceptions, not an API argument. 
        # Suppressing API exceptions would make the effect node report failures as successes.
        # So this option is not allowed to enabled. 
        if "raise_on_failure" in arguments:
            raise ValueError("The 'raise_on_failure' argument is forbidden for all tool calls. Remove it from the arguments and retry.")
        
        return world.apis[app_name][api_name](**arguments)

    @staticmethod
    def _resolve_tool(world: AppWorld, tool_name: str) -> tuple[str, str]:
        app_name, separator, api_name = tool_name.partition(".")
        if not separator or not app_name or not api_name or "." in api_name:
            raise ValueError("Expected a tool name in the form 'app_name.api_name'.")

        if api_name not in world.task.api_docs.get(app_name, {}):
            raise KeyError(f"Unknown tool: {tool_name}")

        return app_name, api_name
