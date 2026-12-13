from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from openai.types.responses import Response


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
        if response.status != "completed":
            raise ValueError(f"Model response {response.id} ended with status {response.status}.")
        calls = [
            {"id": item.call_id, "type": "function",
             "function": {"name": item.name, "arguments": item.arguments}}
            for item in response.output if item.type == "function_call"
        ]
        message = AIMessage(
            content=response.output_text,
            additional_kwargs={"tool_calls": calls},
            response_metadata={"model_name": response.model, "response_id": response.id},
        )
        if response.usage:
            message.usage_metadata = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        payload = self._responses_payload(messages, stop=stop, **kwargs)
        return self._as_chat_result(self.root_client.responses.create(**payload))

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        payload = self._responses_payload(messages, stop=stop, **kwargs)
        return self._as_chat_result(await self.root_async_client.responses.create(**payload))
