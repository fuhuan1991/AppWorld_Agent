from types import SimpleNamespace

import pytest
from openai.types.responses.response_usage import ResponseUsage

from appworld_agent.agent.responses_model import IncompleteModelResponse, ResponsesChatOpenAI
from e2e_test.usage import call_metrics, sum_metrics


MODEL = "gpt-6.2-sol"
USAGE = {
    "input_tokens": 12000, "output_tokens": 1000, "total_tokens": 13000,
    "input_tokens_details": {
        "cached_tokens": 4000, "cache_write_tokens": 7000,
        "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 4000},
    },
    "output_tokens_details": {"reasoning_tokens": 250},
}


def test_responses_usage_charges_each_cache_token_once_and_records_applied_rates():
    metrics = call_metrics(MODEL, USAGE)
    assert metrics["estimated_cost_usd"] == pytest.approx(0.0399)
    assert metrics["pricing"]["source"].startswith("https://developers.openai.com/")
    assert metrics["pricing"]["currency"] == "USD"
    long = call_metrics(MODEL + "-2026-12-13", {**USAGE, "input_tokens": 312000, "total_tokens": 313000})
    assert long["pricing"]["context"] == "long"
    assert long["estimated_cost_usd"] == pytest.approx(1.2748)
    assert call_metrics(MODEL, USAGE, service_tier="priority")["estimated_cost_usd"] is None


def test_missing_usage_and_unknown_prices_remain_unknown_in_run_totals():
    known = call_metrics(MODEL, USAGE)
    usage_only = call_metrics("other-model", {
        "prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 60}, "completion_tokens": 20,
    })
    assert usage_only["cached_input_tokens"] == 60
    assert usage_only["total_tokens"] == 120
    assert sum_metrics([known, usage_only])["estimated_cost_usd"] is None
    assert sum_metrics([known, usage_only])["total_tokens"] == 13120
    assert sum_metrics([known, call_metrics(MODEL, None)])["total_tokens"] is None
    incomplete = {**USAGE, "input_tokens_details": {"cached_tokens": 100}}
    assert call_metrics(MODEL, incomplete)["estimated_cost_usd"] is None


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_response_adapter_preserves_tool_arguments_text_and_usage_before_parsing(status):
    item = SimpleNamespace(type="function_call", call_id="call-1", name="AssessmentOutput", arguments='{"partial":')
    refusal = SimpleNamespace(type="refusal", refusal="Unavailable")
    response = SimpleNamespace(
        id="resp-1", status=status, model=MODEL, service_tier="default", output_text="partial text",
        output=[item, SimpleNamespace(type="message", content=[refusal])],
        usage=ResponseUsage(**USAGE),
    )
    if status == "completed":
        message = ResponsesChatOpenAI._as_chat_result(response).generations[0].message
    else:
        with pytest.raises(IncompleteModelResponse, match=status) as captured:
            ResponsesChatOpenAI._as_chat_result(response)
        message = captured.value.partial_message
    assert message.additional_kwargs["tool_calls"][0]["function"]["arguments"] == '{"partial":'
    assert message.content == "partial text"
    assert message.response_metadata["refusals"] == ["Unavailable"]
    assert message.response_metadata["token_usage"] == USAGE
    assert message.usage_metadata["total_tokens"] == 13000
