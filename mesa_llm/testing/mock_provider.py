"""Mock LLM provider for testing mesa-llm without real API calls.

Usage example::

    from mesa_llm.testing import MockModuleLLM, ScriptedResponse

    # Build scripted responses: first call returns text, second returns a tool call
    responses = [
        ScriptedResponse(content="I should look up the weather."),
        ScriptedResponse(tool_calls=[{"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "London"}'}}]),
    ]
    llm = MockModuleLLM(scripted_responses=responses)

    rsp = llm.generate(prompt="What is the weather like?")
    assert rsp.choices[0].message.content == "I should look up the weather."
    assert llm.call_count == 1

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock


@dataclass
class ScriptedResponse:
    """A single scripted LLM response.

    Parameters
    ----------
    content:
        Text content of the response (used when not a tool call).
    tool_calls:
        List of tool call dicts in the OpenAI format:
        ``[{"id": ..., "type": "function", "function": {"name": ..., "arguments": ...}}]``.
        If non-empty, the response message will have ``tool_calls`` set and
        ``content`` set to None.
    """

    content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _build_mock_response(scripted: ScriptedResponse) -> MagicMock:
    """Build a MagicMock that mimics a litellm completion response."""
    message = MagicMock()
    message.content = scripted.content
    if scripted.tool_calls:
        tool_call_mocks = []
        for tc in scripted.tool_calls:
            tc_mock = MagicMock()
            tc_mock.id = tc.get("id", "mock_call_id")
            tc_mock.type = tc.get("type", "function")
            fn_mock = MagicMock()
            fn_mock.name = tc["function"]["name"]
            fn_mock.arguments = tc["function"]["arguments"]
            tc_mock.function = fn_mock
            tool_call_mocks.append(tc_mock)
        message.tool_calls = tool_call_mocks
    else:
        message.tool_calls = None

    choice = MagicMock()
    choice.message = message

    response = MagicMock()
    response.choices = [choice]
    return response


class MockModuleLLM:
    """A drop-in replacement for ``ModuleLLM`` that returns scripted responses.

    Useful for unit and integration tests that should not make real API calls.

    Parameters
    ----------
    scripted_responses:
        List of ``ScriptedResponse`` objects returned in order. If the list
        is exhausted, the last response is repeated.
    llm_model:
        Model string (cosmetic only; no API call is made).

    Attributes
    ----------
    call_count:
        Number of times ``generate`` or ``agenerate`` has been called.
    call_log:
        List of dicts recording each call's ``prompt``, ``tool_schema``,
        and ``tool_choice``.
    """

    def __init__(
        self,
        scripted_responses: list[ScriptedResponse] | None = None,
        llm_model: str = "mock/mock-model",
    ) -> None:
        self.llm_model = llm_model
        self.system_prompt: str | None = None
        self._responses = scripted_responses or [ScriptedResponse(content="OK")]
        self.call_count: int = 0
        self.call_log: list[dict[str, Any]] = []

    def _next_response(self) -> MagicMock:
        idx = min(self.call_count, len(self._responses) - 1)
        return _build_mock_response(self._responses[idx])

    def generate(
        self,
        prompt: str | list[str] | None = None,
        tool_schema: list[dict] | None = None,
        tool_choice: str = "auto",
        response_format: dict | object | None = None,
    ) -> MagicMock:
        """Return the next scripted response synchronously."""
        self.call_log.append(
            {"prompt": prompt, "tool_schema": tool_schema, "tool_choice": tool_choice}
        )
        response = self._next_response()
        self.call_count += 1
        return response

    async def agenerate(
        self,
        prompt: str | list[str] | None = None,
        tool_schema: list[dict] | None = None,
        tool_choice: str = "auto",
        response_format: dict | object | None = None,
    ) -> MagicMock:
        """Return the next scripted response asynchronously."""
        self.call_log.append(
            {"prompt": prompt, "tool_schema": tool_schema, "tool_choice": tool_choice}
        )
        response = self._next_response()
        self.call_count += 1
        return response
