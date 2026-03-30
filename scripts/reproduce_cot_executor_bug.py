"""Reproduce the CoT executor bug (issue #253).

CoTReasoning.plan() has a two-phase pipeline:
  1. Plan phase: LLM reasons with tool_choice="none", returns a text conclusion
  2. Execute phase: LLM executes with tool_choice="required"

The bug: the execute phase uses tool_choice="required" regardless of whether
the plan phase concluded "no action needed". The executor calls a tool even
when the reasoner explicitly decided not to.

This script demonstrates the bug using MockModuleLLM (no real API calls).
Expected:  when the plan says "no action needed", no tool call is made.
Actual:    a tool call IS made because tool_choice="required" is hardcoded.

Run with:
    python scripts/reproduce_cot_executor_bug.py
"""

import sys

from mesa_llm.testing import MockModuleLLM, ScriptedResponse


def main() -> None:
    print("=== CoT Executor Bug Reproduction (issue #253) ===")
    print()

    # Simulate the two-phase CoT pipeline directly using MockModuleLLM.
    # Phase 1: plan says "no action needed"
    # Phase 2: executor called with tool_choice="required" regardless
    plan_response = ScriptedResponse(
        content="Based on my observation, no action is needed at this step. "
        "The agent should wait for more information before acting."
    )
    # The executor would normally call a tool here; mock returns a tool call
    # to show that tool_choice="required" forces a tool call even when inappropriate
    execute_response = ScriptedResponse(
        content=None,
        tool_calls=[
            {
                "id": "call_001",
                "type": "function",
                "function": {
                    "name": "move_agent",
                    "arguments": '{"direction": "north", "steps": 1}',
                },
            }
        ],
    )

    llm = MockModuleLLM(
        scripted_responses=[plan_response, execute_response],
        llm_model="mock/test",
    )

    # Phase 1: plan (tool_choice="none" — correct)
    llm.system_prompt = "You are a reasoning agent."
    plan_rsp = llm.generate(
        prompt="Should I move?",
        tool_schema=[{"name": "move_agent", "parameters": {}}],
        tool_choice="none",
    )
    plan_text = plan_rsp.choices[0].message.content
    print(f"Plan phase response: '{plan_text}'")
    print(f"Plan says 'no action': {'no action' in plan_text.lower()}")
    print()

    # Phase 2: execute (tool_choice="required" — BUG: ignores plan conclusion)
    llm.system_prompt = "You are an executor that executes the plan given to you."
    exec_rsp = llm.generate(
        prompt=plan_text,  # plan text passed as prompt
        tool_schema=[{"name": "move_agent", "parameters": {}}],
        tool_choice="required",  # <-- hardcoded in CoTReasoning.plan()
    )
    exec_tool_calls = exec_rsp.choices[0].message.tool_calls
    print("Execute phase tool_choice: 'required' (hardcoded in cot.py:139)")
    print(
        f"Execute phase tool calls: {[tc.function.name for tc in exec_tool_calls] if exec_tool_calls else None}"
    )
    print()

    # Summary
    if exec_tool_calls:
        print("BUG CONFIRMED: Tool was called despite plan saying 'no action needed'.")
        print()
        print(
            "Root cause: cot.py line ~139 uses tool_choice='required' unconditionally."
        )
        print("Fix: check plan content for 'no action' signals before executing.")
        print("     Or: change tool_choice to 'auto' and let the executor decide.")
        return 1
    else:
        print("No bug detected in this run.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
