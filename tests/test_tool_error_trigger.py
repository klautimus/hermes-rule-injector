"""Regression: the ``tool_error`` trigger must match when the host reports an error.

The shipped ``tool-result-lies-are-signal`` rule uses ``trigger.type ==
"tool_error"``. The dispatch table had no case for it, so the rule could never
fire. The host passes ``status``, ``error_type`` and ``error_message`` to the
``transform_tool_result`` hook; the trigger reads ``status``.
"""

from matchers import CompiledRule, MatchContext, RuleMatcher
from rules import Rule, RuleStore


def _rule(trigger=None):
    return Rule(
        id="tool-error-rule",
        name="tool-error-rule",
        hook="transform_tool_result",
        priority=1,
        trigger=trigger or {"type": "tool_error"},
        inject={"result_suffix": "[tool-error-rule] guidance"},
    )


def _ctx(status):
    return MatchContext(
        hook="transform_tool_result",
        tool_name="read_file",
        tool_result="boom",
        tool_status=status,
    )


def test_tool_error_matches_when_status_is_error():
    assert CompiledRule(_rule()).matches(_ctx("error"))


def test_tool_error_does_not_match_when_status_is_ok():
    assert not CompiledRule(_rule()).matches(_ctx("ok"))


def test_tool_error_does_not_match_when_status_is_empty():
    assert not CompiledRule(_rule()).matches(_ctx(""))


def test_run_transform_populates_status_from_host_kwargs(tmp_path):
    store = RuleStore(str(tmp_path / "rules.json"))
    store.save([_rule()])
    matcher = RuleMatcher(store)

    out = matcher.run_transform_tool_result({
        "tool_name": "terminal",
        "args": {"command": "false"},
        "result": "exit 1",
        "status": "error",
        "error_type": "RuntimeError",
        "error_message": "exit 1",
        "session_id": "sess-err-1",
    })
    assert "[tool-error-rule] guidance" in out

    out_ok = matcher.run_transform_tool_result({
        "tool_name": "terminal",
        "args": {"command": "true"},
        "result": "ok",
        "status": "ok",
        "session_id": "sess-err-2",
    })
    assert "[tool-error-rule] guidance" not in out_ok
