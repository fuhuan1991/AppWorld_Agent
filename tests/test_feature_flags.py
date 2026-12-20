import pytest

from appworld_agent.feature_flags import FEATURE_FLAGS_PATH, load_feature_flags


def test_default_file_loads_independently_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert FEATURE_FLAGS_PATH.is_absolute()
    assert load_feature_flags() == load_feature_flags(FEATURE_FLAGS_PATH)


@pytest.mark.parametrize("value", [True, False])
def test_feature_flags_are_immutable_and_preserve_config_keys(tmp_path, value):
    path = tmp_path / "feature_flags.toml"
    path.write_text(f"KEY_WORD_TOOL_SERCH = {str(value).lower()}\n")
    flags = load_feature_flags(path)
    assert flags.keyword_tool_search is value
    assert flags.dict(by_alias=True) == {"KEY_WORD_TOOL_SERCH": value}
    with pytest.raises(TypeError):
        flags.keyword_tool_search = not value


@pytest.mark.parametrize("contents, expected", [
    ("", "KEY_WORD_TOOL_SERCH"),
    ('KEY_WORD_TOOL_SERCH = "true"', "KEY_WORD_TOOL_SERCH"),
    ("KEY_WORD_TOOL_SERCH = 1", "KEY_WORD_TOOL_SERCH"),
    ("KEY_WORD_TOOL_SERCH = false\nUNKNOWN_FLAG = true", "UNKNOWN_FLAG"),
    ("KEY_WORD_TOOL_SERCH =", "Invalid feature flag configuration"),
])
def test_invalid_flags_report_config_path_and_problem(tmp_path, contents, expected):
    path = tmp_path / "feature_flags.toml"
    path.write_text(contents)
    with pytest.raises(ValueError) as error:
        load_feature_flags(path)
    assert str(path) in str(error.value)
    assert expected in str(error.value)


def test_missing_file_reports_config_path(tmp_path):
    path = tmp_path / "missing.toml"
    with pytest.raises(ValueError, match="missing.toml"):
        load_feature_flags(path)
