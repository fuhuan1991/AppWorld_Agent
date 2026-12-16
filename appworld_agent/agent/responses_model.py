from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from openai.types.responses import Response


class IncompleteModelResponse(ValueError):
    """Keep the provider's partial message available to model error callbacks."""

    def __init__(self, response: Response, partial_message: AIMessage) -> None:
        super().__init__(f"Model response {response.id} ended with status {response.status}.")
        self.partial_message = partial_message


class ResponsesChatOpenAI(ChatOpenAI):
    """Use the Responses API for AppWorld's structured, text-only assessment turns."""

    disable_streaming: bool = True

    @property
    def _default_params(self) -> dict[str, Any]:
        return {"model": self.model_name, "store": False, **self.model_kwargs}

    def _responses_payload(self, messages: list[BaseMessage], **kwargs: Any) -> dict:
        payload = super()._get_request_payload(messages, **kwargs)
        payload["input"] = payload.pop("messages")
        if "tools" in payload:
            payload["tools"] = [
                {"type": "function", "strict": False, **tool["function"]}
                for tool in payload["tools"]
            ]
        choice = payload.get("tool_choice")
        if isinstance(choice, dict):
            payload["tool_choice"] = {"type": "function", "name": choice["function"]["name"]}
        return payload

    @staticmethod
    def _as_chat_result(response: Response) -> ChatResult:
        calls = [
            {"id": item.call_id, "type": "function",
             "function": {"name": item.name, "arguments": item.arguments}}
            for item in response.output if item.type == "function_call"
        ]
        metadata = {"model_name": response.model, "response_id": response.id, "status": response.status}
        refusals = [
            part.refusal for item in response.output if item.type == "message"
            for part in item.content if part.type == "refusal"
        ]
        if refusals:
            metadata["refusals"] = refusals
        if tier := getattr(response, "service_tier", None):
            metadata["service_tier"] = tier
        if details := getattr(response, "incomplete_details", None):
            metadata["incomplete_details"] = details.model_dump(exclude_none=True)
        if error := getattr(response, "error", None):
            metadata["error"] = error.model_dump(exclude_none=True)
        if response.usage is not None:
            metadata["token_usage"] = response.usage.model_dump(exclude_none=True)
        message = AIMessage(
            content=response.output_text,
            additional_kwargs={"tool_calls": calls},
            response_metadata=metadata,
        )
        if response.usage:
            message.usage_metadata = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        if response.status != "completed":
            raise IncompleteModelResponse(response, message)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        payload = self._responses_payload(messages, stop=stop, **kwargs)
        return self._as_chat_result(self.root_client.responses.create(**payload))

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        payload = self._responses_payload(messages, stop=stop, **kwargs)
        return self._as_chat_result(await self.root_async_client.responses.create(**payload))
