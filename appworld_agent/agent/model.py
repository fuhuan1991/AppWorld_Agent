import os
import tomllib
from pathlib import Path

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Extra, PositiveFloat, constr

from appworld_agent.agent.responses_model import ResponsesChatOpenAI


DEFAULT_MODEL_CONFIG = Path(__file__).with_name("model.toml")


class ModelConfigurationError(ValueError):
    """The configured model cannot be initialized."""


SettingText = constr(strict=True, strip_whitespace=True, min_length=1)


class ModelSettings(BaseModel, extra=Extra.forbid):
    name: SettingText
    base_url: SettingText
    api_key_env: SettingText
    timeout_seconds: PositiveFloat


def read_file_secret(config_path: Path, name: str) -> str | None:
    secrets_path = Path(config_path).with_name("secrets.toml")
    try:
        with secrets_path.open("rb") as secrets_file:
            value = tomllib.load(secrets_file).get(name)
    except FileNotFoundError:
        return None
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ModelConfigurationError(f"Could not read {secrets_path}.") from exc
    return value.strip() if isinstance(value, str) and value.strip() else None


def load_model(config_path: Path = DEFAULT_MODEL_CONFIG) -> ChatOpenAI:
    try:
        with Path(config_path).open("rb") as config_file:
            settings = ModelSettings.parse_obj(tomllib.load(config_file)["model"])
    except (OSError, KeyError, ValueError) as exc:
        raise ModelConfigurationError(f"Invalid model configuration at {config_path}: {exc}") from exc

    api_key = os.environ.get(settings.api_key_env) or read_file_secret(config_path, settings.api_key_env)
    if not api_key:
        secrets_path = Path(config_path).with_name("secrets.toml")
        raise ModelConfigurationError(
            f"Set {settings.api_key_env} in {secrets_path} or in the environment."
        )

    try:
        chat_model = ResponsesChatOpenAI if settings.name == "gpt-6.2-sol" else ChatOpenAI
        return chat_model(
            name="ChatOpenAI",
            model=settings.name,
            api_key=api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=0,
        )
    except ValueError as exc:
        raise ModelConfigurationError("Could not initialize the configured chat model.") from exc
