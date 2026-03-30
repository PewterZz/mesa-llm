"""Tests for the MockModuleLLM testing utility."""

import pytest

from mesa_llm.testing import MockModuleLLM, ScriptedResponse


class TestMockModuleLLM:
    def test_returns_scripted_text_response(self):
        llm = MockModuleLLM([ScriptedResponse(content="Hello world")])
        rsp = llm.generate(prompt="Hi")
        assert rsp.choices[0].message.content == "Hello world"
        assert llm.call_count == 1

    def test_returns_scripted_tool_call_response(self):
        tc = {
            "id": "c1",
            "type": "function",
            "function": {"name": "my_tool", "arguments": "{}"},
        }
        llm = MockModuleLLM([ScriptedResponse(tool_calls=[tc])])
        rsp = llm.generate(prompt="Do something", tool_schema=[{"name": "my_tool"}])
        assert rsp.choices[0].message.tool_calls is not None
        assert rsp.choices[0].message.tool_calls[0].function.name == "my_tool"

    def test_call_log_records_inputs(self):
        llm = MockModuleLLM([ScriptedResponse(content="ok")])
        llm.generate(prompt="test", tool_choice="none")
        assert llm.call_log[0]["prompt"] == "test"
        assert llm.call_log[0]["tool_choice"] == "none"

    def test_repeats_last_response_when_exhausted(self):
        llm = MockModuleLLM(
            [ScriptedResponse(content="first"), ScriptedResponse(content="last")]
        )
        llm.generate(prompt="1")
        llm.generate(prompt="2")
        rsp = llm.generate(prompt="3")  # beyond list
        assert rsp.choices[0].message.content == "last"
        assert llm.call_count == 3

    @pytest.mark.asyncio
    async def test_agenerate_returns_scripted_response(self):
        llm = MockModuleLLM([ScriptedResponse(content="async response")])
        rsp = await llm.agenerate(prompt="async test")
        assert rsp.choices[0].message.content == "async response"
        assert llm.call_count == 1
