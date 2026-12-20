from types import SimpleNamespace
from unittest.mock import Mock, patch, sentinel

import pytest

from appworld_agent import feature_flags
from appworld_agent.environment.environment import Environment
from appworld_agent.feature_flags import FeatureFlags
from appworld_agent.toolBox.tool_search import ToolSearchIndex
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


def test_config_changes_only_affect_new_toolboxes(tmp_path, monkeypatch, world):
    path = tmp_path / "feature_flags.toml"
    monkeypatch.setattr(feature_flags, "FEATURE_FLAGS_PATH", path)
    path.write_text("KEY_WORD_TOOL_SERCH = false\n")
    # No catalog is needed when search is disabled.
    disabled = Toolbox(SimpleNamespace())
    path.write_text("KEY_WORD_TOOL_SERCH = true\n")
    enabled = Toolbox(SimpleNamespace(world=world))
    path.write_text("KEY_WORD_TOOL_SERCH = false\n")

    assert not disabled.feature_flags.keyword_tool_search
    with pytest.raises(RuntimeError, match="disabled"):
        disabled.tool_search(queries=[{"keywords": ["search"]}])
    assert enabled.feature_flags.keyword_tool_search
    assert enabled.tool_search(queries=[{"keywords": ["search"]}])["tools"]
    with pytest.raises(AttributeError):
        enabled.feature_flags = disabled.feature_flags


def test_search_returns_independent_compact_docs_without_executing(world):
    doc = world.task.api_docs["mail"]["search"]
    doc["parameters"] = [
        {"name": "access_token", "required": True, "type": "string", "default": None},
        {"name": "query", "required": False, "type": "string", "default": ""},
        {"name": "read", "required": False, "type": "boolean", "default": False},
        {"name": "page_index", "required": False, "type": "integer", "default": 0, "constraints": [">= 0"]},
        {"name": "tags", "required": False, "type": "list[string]", "constraints": []},
    ]
    toolbox = Toolbox(SimpleNamespace(world=world), feature_flags=FeatureFlags(KEY_WORD_TOOL_SERCH=True))
    result = toolbox.tool_search(queries=[{"keywords": ["mail.search"]}])
    assert result == {
        "tools": [{
            "name": "mail.search", "description": "Find messages.",
            "required": {"access_token": "string"},
            "optional": {"query": "string", "read": "boolean", "page_index": "integer", "tags": "list[string]"},
            "defaults": {"query": "", "read": False, "page_index": 0},
            "constraints": {"page_index": [">= 0"]},
        }],
        "misses": [],
    }
    result["tools"][0]["constraints"]["page_index"].clear()
    assert doc["parameters"][3]["constraints"] == [">= 0"]
    world.apis["mail"]["search"].assert_not_called()


def test_search_reuses_index_until_the_active_catalog_changes(world):
    environment = SimpleNamespace(world=world)
    with patch("appworld_agent.toolBox.toolbox.ToolSearchIndex", wraps=ToolSearchIndex) as build:
        toolbox = Toolbox(environment, feature_flags=FeatureFlags(KEY_WORD_TOOL_SERCH=True))
        assert build.call_count == 1
        queries = [{"keywords": ["search"]}]
        assert len(toolbox.tool_search(queries=queries)["tools"]) == 2
        environment.world = SimpleNamespace(task=world.task)
        assert len(toolbox.tool_search(queries=queries)["tools"]) == 2
        assert build.call_count == 1

        environment.world = SimpleNamespace(task=SimpleNamespace(
            api_docs={"notes": {"search": {"description": "Find notes."}}}
        ))
        build.side_effect = RuntimeError("Failed to rebuild.")
        with pytest.raises(RuntimeError, match="Failed to rebuild"):
            toolbox.tool_search(queries=queries)
        build.side_effect = None
        tools = toolbox.tool_search(queries=queries)["tools"]
        assert [tool["name"] for tool in tools] == ["notes.search"]
        assert build.call_count == 3


def test_search_refreshes_local_and_global_ranking_when_docs_change(world):
    def catalog(extra):
        return {"mail": {name: {"description": ""} for name in ("alpha", "beta", extra)}}

    world.task.api_docs = catalog("alpha_extra")
    toolbox = Toolbox(SimpleNamespace(world=world), feature_flags=FeatureFlags(KEY_WORD_TOOL_SERCH=True))
    query = {"keywords": ["alpha", "beta"]}
    scopes = [query, dict(query, app_name="mail")]
    for scope in scopes:
        assert toolbox.tool_search(queries=[scope])["tools"][0]["name"] == "mail.beta"

    world.task.api_docs = catalog("beta_extra")
    for scope in scopes:
        assert toolbox.tool_search(queries=[scope])["tools"][0]["name"] == "mail.alpha"


def test_search_cannot_read_old_docs_after_close(world):
    with patch.object(Environment, "_create_world", return_value=world):
        environment = Environment("test-task", "http://localhost")
    world.close = Mock()
    toolbox = Toolbox(environment, feature_flags=FeatureFlags(KEY_WORD_TOOL_SERCH=True))
    environment.close()
    with pytest.raises(RuntimeError, match="environment is closed"):
        toolbox.tool_search(queries=[{"keywords": ["search"]}])
