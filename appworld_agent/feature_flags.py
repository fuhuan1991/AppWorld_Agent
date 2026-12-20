"""Load the immutable feature settings shared by one task."""

import tomllib
from pathlib import Path

from pydantic import BaseModel, Extra, Field, StrictBool


FEATURE_FLAGS_PATH = Path(__file__).with_name("feature_flags.toml")


class FeatureFlags(BaseModel, extra=Extra.forbid, frozen=True):
    keyword_tool_search: StrictBool = Field(alias="KEY_WORD_TOOL_SERCH")


def load_feature_flags(path: Path | None = None) -> FeatureFlags:
    """Read and validate all flags together, independent of the working directory."""
    config_path = FEATURE_FLAGS_PATH if path is None else path
    try:
        with config_path.open("rb") as config:
            return FeatureFlags.parse_obj(tomllib.load(config))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid feature flag configuration at {config_path}: {exc}") from exc
