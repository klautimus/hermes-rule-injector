"""Regression: a dict tool result must not disable transform_tool_result rules.

read_file on a missing file returns a dict such as
``{"error": "...", "not_found": true}`` rather than a string. The blocklist
check inside the rule loop used to slice that dict, raise TypeError, and the
per-rule exception handler silently skipped every rule on the hook.
"""

from matchers import RuleMatcher
from rules import Rule, RuleStore

MISSING_FILE_RESULT = {"error": "File not found: /tmp/nope.txt", "not_found": True}


def _rule(rule_id, trigger):
    return Rule(
        id=rule_id,
        name=rule_id,
        hook="transform_tool_result",
        priority=1,
        trigger=trigger,
        inject={"result_suffix": f"[{rule_id}] guidance"},
    )


def _matcher(tmp_path, rules):
    store = RuleStore(str(tmp_path / "rules.json"))
    store.save(rules)
    return RuleMatcher(store)


def test_tool_name_rule_fires_when_result_is_dict(tmp_path):
    matcher = _matcher(
        tmp_path,
        [_rule("name-only", {"type": "tool_name", "tool_names": ["read_file"]})],
    )
    out = matcher.run_transform_tool_result({
        "tool_name": "read_file",
        "args": {"path": "/tmp/nope.txt"},
        "result": MISSING_FILE_RESULT,
        "session_id": "sess-dict-1",
    })
    assert isinstance(out, str)
    assert "[name-only] guidance" in out


def test_dict_result_does_not_disable_other_rules(tmp_path):
    matcher = _matcher(
        tmp_path,
        [
            _rule("first", {"type": "tool_name", "tool_names": ["read_file"]}),
            _rule("second", {"type": "tool_name", "tool_names": ["read_file"]}),
        ],
    )
    out = matcher.run_transform_tool_result({
        "tool_name": "read_file",
        "args": {"path": "/tmp/nope.txt"},
        "result": MISSING_FILE_RESULT,
        "session_id": "sess-dict-2",
    })
    assert "[first] guidance" in out
    assert "[second] guidance" in out


def test_dict_result_is_coerced_to_text_in_returned_value(tmp_path):
    matcher = _matcher(
        tmp_path,
        [_rule("name-only", {"type": "tool_name", "tool_names": ["read_file"]})],
    )
    out = matcher.run_transform_tool_result({
        "tool_name": "read_file",
        "args": {},
        "result": MISSING_FILE_RESULT,
        "session_id": "sess-dict-3",
    })
    # The original result must survive as text: the dict is JSON-encoded once
    # at the boundary, not left as a dict to be concatenated.
    assert '"not_found": true' in out


def test_dict_result_is_returned_unchanged_when_no_rule_fires(tmp_path):
    # When nothing fires, the host must get back exactly what it sent: the
    # original dict, not a JSON-encoded string.
    matcher = _matcher(
        tmp_path,
        [_rule("other-tool", {"type": "tool_name", "tool_names": ["terminal"]})],
    )
    out = matcher.run_transform_tool_result({
        "tool_name": "read_file",
        "args": {},
        "result": MISSING_FILE_RESULT,
        "session_id": "sess-dict-4",
    })
    assert out is MISSING_FILE_RESULT
