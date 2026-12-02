"""Behavior: voice-scoped tool calls are default-deny with a non-overridable dangerous set."""

import pytest

from matrix_caller.policy import PolicyConfigError, VoicePolicy

ESCAPES = [
    ("terminal", {"command": "rm -rf ~"}),
    ("execute_code", {"code": "import os"}),
    ("process", {"action": "kill"}),
    ("delegate_task", {"goal": "delete my emails"}),
    ("browser_navigate", {"url": "https://bank.example"}),
    ("computer_use", {"action": "click"}),
    ("write_file", {"path": "x"}),
    ("patch", {"path": "x"}),
    ("send_message", {"target": "x", "message": "hi"}),
    ("cronjob", {"action": "create"}),
    ("call_me", {"reason": "nested call"}),
    ("skill_manage", {"action": "delete"}),
    ("mcp__gmail__send_email", {}),
    ("stripe_create_payment", {}),
    ("delete_calendar_event", {}),
    ("update_credentials", {}),
]


@pytest.mark.parametrize("tool, args", ESCAPES)
def test_dangerous_and_escape_tools_are_always_denied(tool, args):
    decision = VoicePolicy().decide(tool, args)
    assert not decision.allowed
    assert "typed" in decision.message


def test_unknown_tools_are_denied_by_default():
    assert not VoicePolicy().decide("some_new_plugin_tool", {}).allowed


def test_default_allowlist_permits_read_only_tools():
    policy = VoicePolicy()
    assert policy.decide("web_search", {"query": "weather"}).allowed
    assert policy.decide("call_status", {"call_id": "call_x"}).allowed


def test_argument_predicates_restrict_multi_action_tools():
    policy = VoicePolicy()
    assert policy.decide("memory", {"action": "read"}).allowed
    assert not policy.decide("memory", {"action": "remove", "target": "x"}).allowed
    assert not policy.decide("memory", {}).allowed  # missing discriminator fails closed


def test_operator_cannot_allowlist_a_hard_denied_tool():
    with pytest.raises(PolicyConfigError):
        VoicePolicy(allowed={"terminal": {}})
    with pytest.raises(PolicyConfigError):
        VoicePolicy(allowed={"mcp__bank__transfer": {}})


def test_operator_allowlist_extends_with_predicates():
    policy = VoicePolicy(allowed={"todo": {"action": ["list"]}})
    assert policy.decide("todo", {"action": "list"}).allowed
    assert not policy.decide("todo", {"action": "add"}).allowed
    assert not policy.decide("web_search", {"query": "x"}).allowed  # replaced default set
