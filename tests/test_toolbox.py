from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest

from appworld_agent.toolBox.toolbox import Toolbox


@pytest.fixture
def world():
    task = SimpleNamespace(
        app_descriptions={"mail": "Read messages.", "music": "Browse songs."},
        api_docs={
            "mail": {
                "search": {
                    "description": "Find messages.",
                    "parameters": [{"name": "query", "required": True}],
                    "response_schemas": {"success": [{"subject": "string"}]},
                },
                "list_folders": {"description": "List folders.", "parameters": []},
            },
            "music": {"search": {"description": "Find songs.", "parameters": []}},
        },
    )
    return SimpleNamespace(
        task=task,
        apis={"mail": {"search": Mock(), "list_folders": Mock()}, "music": {"search": Mock()}},
    )


@pytest.fixture
def toolbox(world):
    return Toolbox(SimpleNamespace(world=world))


def test_list_apps_returns_an_independent_catalog(toolbox):
    apps = toolbox.list_apps()
    assert apps == {"mail": "Read messages.", "music": "Browse songs."}

    del apps["mail"]
    assert "mail" in toolbox.list_apps()


def test_list_tools_returns_names_and_descriptions_for_one_app(toolbox):
    tools = sorted(toolbox.list_tools("mail"), key=lambda tool: tool["name"])

    assert tools == [
        {"name": "mail.list_folders", "description": "List folders."},
        {"name": "mail.search", "description": "Find messages."},
    ]


def test_discovered_name_can_be_used_for_lookup_and_execution(toolbox, world):
    name = toolbox.list_tools("music")[0]["name"]
    world.apis["music"]["search"].return_value = sentinel.songs

    assert toolbox.get_tool_description(name)["description"] == "Find songs."
    assert toolbox.call_tool(name, {}) is sentinel.songs
    world.apis["music"]["search"].assert_called_once_with()
    world.apis["mail"]["search"].assert_not_called()


def test_get_tool_description_returns_an_independent_copy_of_full_docs(toolbox, world):
    original = world.task.api_docs["mail"]["search"]
    doc = toolbox.get_tool_description("mail.search")

    assert doc == {"name": "mail.search", **original}
    doc["parameters"][0]["required"] = False
    assert original["parameters"][0]["required"] is True


def test_call_tool_passes_keyword_arguments_and_returns_api_result(toolbox, world):
    search = world.apis["mail"]["search"]
    search.return_value = [{"subject": "Train tickets"}]

    result = toolbox.call_tool("mail.search", {"query": "tickets"})

    search.assert_called_once_with(query="tickets")
    assert result is search.return_value


@pytest.mark.parametrize("name", ["search", ".search", "mail.", "mail.search.extra"])
def test_lookup_and_execution_reject_malformed_names(toolbox, name):
    with pytest.raises(ValueError):
        toolbox.get_tool_description(name)
    with pytest.raises(ValueError):
        toolbox.call_tool(name, {})


@pytest.mark.parametrize("name", ["calendar.search", "mail.unlisted"])
def test_lookup_and_execution_reject_undocumented_tools(toolbox, world, name):
    unlisted = Mock()
    world.apis["mail"]["unlisted"] = unlisted

    with pytest.raises(KeyError, match="Unknown tool"):
        toolbox.get_tool_description(name)
    with pytest.raises(KeyError, match="Unknown tool"):
        toolbox.call_tool(name, {})
    unlisted.assert_not_called()


def test_call_tool_rejects_failure_handling_override(toolbox, world):
    with pytest.raises(ValueError, match="raise_on_failure"):
        toolbox.call_tool("mail.search", {"raise_on_failure": False})
    world.apis["mail"]["search"].assert_not_called()


def test_call_tool_propagates_api_errors(toolbox, world):
    world.apis["mail"]["search"].side_effect = RuntimeError("Search failed")

    with pytest.raises(RuntimeError, match="Search failed"):
        toolbox.call_tool("mail.search", {"query": "tickets"})


def test_toolbox_uses_the_current_world_after_replacement(world):
    environment = SimpleNamespace(world=world)
    toolbox = Toolbox(environment)
    search = Mock(return_value=sentinel.new_results)
    environment.world = SimpleNamespace(
        task=SimpleNamespace(
            app_descriptions={"mail": "New mailbox."},
            api_docs={"mail": {"search": {"description": "Search the new mailbox."}}},
        ),
        apis={"mail": {"search": search}},
    )

    assert toolbox.list_apps() == {"mail": "New mailbox."}
    assert toolbox.list_tools("mail") == [
        {"name": "mail.search", "description": "Search the new mailbox."}
    ]
    assert toolbox.get_tool_description("mail.search")["description"] == "Search the new mailbox."
    assert toolbox.call_tool("mail.search", {"query": "tickets"}) is sentinel.new_results
    world.apis["mail"]["search"].assert_not_called()
