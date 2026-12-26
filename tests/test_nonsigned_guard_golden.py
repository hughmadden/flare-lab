"""Cross-language golden vector round-trip tests for NonSignedGuard (`nonsigned_guard_golden_v1.json`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from flare_lab.nonsigned_guard import (
    SHARED_WS_CLASS,
    NonSignedGuard,
    _INVISIBLE_CF_RE,
    _ROLE_CLEAN_RE,
    _ROLE_MARKER_OPEN_RE,
    _ROLE_MARKER_RE,
    _UNTRUSTED_TAG_COMPLETE_RE,
    _UNTRUSTED_TAG_OPEN_RE,
    _trim_shared_ws,
    build_data_plane_system_policy,
    extract_text_untrusted_char_spans,
    extract_text_untrusted_utf8_spans,
    extract_untrusted_char_spans,
    extract_untrusted_utf8_spans,
    neutralize_untrusted_text,
    parse_session_secret_bytes,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "nonsigned_guard_golden_v1.json"
GENERATOR_PATH = REPO_ROOT / "scripts" / "generate_nonsigned_guard_golden.py"


def _load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _load_generator_module() -> Any:
    spec = importlib.util.spec_from_file_location("generate_nonsigned_guard_golden", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_target_text(messages: list[dict[str, Any]], entry: dict[str, Any]) -> str:
    content = messages[entry["message_index"]]["content"]
    if "block_index" not in entry:
        assert isinstance(content, str)
        return content
    blk = content[entry["block_index"]]
    if "content_index" in entry:
        sub = blk["content"][entry["content_index"]]
        return sub if isinstance(sub, str) else sub["text"]
    if isinstance(blk, str):
        return blk
    if isinstance(blk.get("text"), str):
        return blk["text"]
    return blk["content"]


def test_golden_fixture_matches_generator_and_is_ascii_clean() -> None:
    assert GOLDEN_PATH.exists(), f"Missing golden fixture: {GOLDEN_PATH}"
    raw_text = GOLDEN_PATH.read_text(encoding="utf-8")
    # ASCII-only JSON prevents hidden bidi/invisible control characters in Git diffs
    assert raw_text.isascii()

    gen = _load_generator_module()
    expected_rendered = gen.serialize_golden_fixture(gen.build_golden_fixture())
    assert raw_text == expected_rendered
    assert gen.main(["--check", "--output", str(GOLDEN_PATH)]) == 0

    fixture = _load_golden()
    assert fixture["spec_notes"]["shared_whitespace_class"] == SHARED_WS_CLASS
    assert len(fixture["spec_notes"]["shared_whitespace_codepoints"]) == 29


def test_golden_hmac_nonces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _load_golden()
    hmac_sec = fixture["hmac_nonces"]

    raw_secret = hmac_sec["raw_secret_utf8"].encode("utf-8")
    assert raw_secret.hex() == hmac_sec["raw_secret_hex"]

    # Hex secret file parsing + NonSignedGuard.from_env()
    hex_file = tmp_path / "key_hex.txt"
    hex_file.write_text(hmac_sec["hex_secret_file_contents"], encoding="utf-8")
    assert parse_session_secret_bytes(hex_file.read_bytes()).hex() == hmac_sec["hex_secret_decoded_hex"]
    monkeypatch.setenv("FLARE_NONSIGNED_SECRET_FILE", str(hex_file))
    hex_guard = NonSignedGuard.from_env()

    # Raw secret file parsing + NonSignedGuard.from_env()
    raw_file = tmp_path / "key_raw.txt"
    raw_file.write_text(hmac_sec["raw_secret_file_contents"], encoding="utf-8")
    assert parse_session_secret_bytes(raw_file.read_bytes()).hex() == hmac_sec["raw_secret_file_decoded_hex"]
    monkeypatch.setenv("FLARE_NONSIGNED_SECRET_FILE", str(raw_file))
    raw_file_guard = NonSignedGuard.from_env()

    raw_guard = NonSignedGuard(session_secret=raw_secret)

    for guard, cases in (
        (raw_guard, hmac_sec["raw_secret_cases"]),
        (hex_guard, hmac_sec["hex_file_cases"]),
        (raw_file_guard, hmac_sec["raw_file_cases"]),
    ):
        for case in cases:
            got = guard.derive_session_nonce(
                case["session_id"],
                session_epoch=case["session_epoch"],
                principal_id=case["principal_id"],
            )
            assert got == case["expected_nonce"], f"HMAC mismatch on {case['id']}"

    # Stateful epoch rotation sequence 0 -> 1 -> 2
    rot = hmac_sec["rotation_sequence"]
    rot_guard = NonSignedGuard(session_secret=raw_secret)
    e0 = rot_guard.derive_session_nonce(rot["session_id"], principal_id=rot["principal_id"])
    e1 = rot_guard.rotate_session_nonce(rot["session_id"], principal_id=rot["principal_id"])
    e2 = rot_guard.rotate_session_nonce(rot["session_id"], principal_id=rot["principal_id"])
    assert [e0, e1, e2] == [item["expected_nonce"] for item in rot["epochs"]]
    assert len({e0, e1, e2}) == 3

    # Invalid inputs fail closed
    for bad in hmac_sec["invalid_inputs"]:
        if bad["kind"] == "derive":
            with pytest.raises(ValueError):
                raw_guard.derive_session_nonce(
                    bad["session_id"],
                    session_epoch=bad["session_epoch"],
                    principal_id=bad["principal_id"],
                )
            if bad["session_epoch"] >= 0:
                with pytest.raises(ValueError):
                    raw_guard.rotate_session_nonce(
                        bad["session_id"],
                        principal_id=bad["principal_id"],
                    )
                with pytest.raises(ValueError):
                    NonSignedGuard._epoch_key(bad["session_id"], bad["principal_id"])
        elif bad["kind"] == "secret":
            with pytest.raises(ValueError):
                NonSignedGuard(session_secret=bad["raw_utf8"].encode("utf-8"))
        elif bad["kind"] == "secret_file":
            with pytest.raises(ValueError):
                parse_session_secret_bytes(bad["file_contents"].encode("utf-8"))


def test_golden_sanitization_and_idempotency() -> None:
    fixture = _load_golden()
    vectors = fixture["sanitization"]
    assert len(vectors) >= 20

    def _separate_pass_reference(text: str) -> tuple[str, int]:
        escapes = 0

        def _sub_cf(_: Any) -> str:
            nonlocal escapes
            escapes += 1
            return ""

        out = _INVISIBLE_CF_RE.sub(_sub_cf, text)

        def _sub_tag(m: Any) -> str:
            nonlocal escapes
            escapes += 1
            return f"[escaped_{'close_' if m.group(1) else ''}untrusted_data_tag]"

        out = _UNTRUSTED_TAG_COMPLETE_RE.sub(_sub_tag, out)

        def _sub_bare(m: Any) -> str:
            nonlocal escapes
            escapes += 1
            return f"[escaped_{'close_' if m.group(1) else ''}untrusted_data_tag"

        out = _UNTRUSTED_TAG_OPEN_RE.sub(_sub_bare, out)

        def _sub_role(m: Any) -> str:
            nonlocal escapes
            escapes += 1
            cleaned = _trim_shared_ws(_ROLE_CLEAN_RE.sub("", m.group(0)))
            return f"[escaped_delimiter:{cleaned[:48]}]"

        out = _ROLE_MARKER_RE.sub(_sub_role, out)
        out = _ROLE_MARKER_OPEN_RE.sub(_sub_role, out)
        return out, escapes

    for vec in vectors:
        got_out, got_esc = neutralize_untrusted_text(vec["input"])
        assert got_out == vec["expected_output"], f"Sanitization output mismatch: {vec['id']}"
        assert got_esc == vec["expected_escapes"], f"Sanitization escapes mismatch: {vec['id']}"
        assert _separate_pass_reference(vec["input"]) == (got_out, got_esc), (
            f"Separate-pass Pass 2/3/4/4b reference drifted on {vec['id']}"
        )

        idem_out, idem_esc = neutralize_untrusted_text(got_out)
        assert idem_out == got_out, f"Non-idempotent output: {vec['id']}"
        assert idem_esc == vec["idempotent_escapes"] == 0, f"Non-zero idempotency escapes: {vec['id']}"


def test_golden_system_policies() -> None:
    fixture = _load_golden()
    policies = fixture["system_policies"]

    for name, case in policies.items():
        got = build_data_plane_system_policy(case["nonce"], prior_nonces=case["prior_nonces"])
        assert got == case["expected_policy"], f"System policy mismatch: {name}"

    assert (
        policies["single_nonce"]["expected_policy"]
        == policies["single_nonce_empty_prior"]["expected_policy"]
        == policies["single_nonce_self_in_prior"]["expected_policy"]
    )
    assert policies["multi_nonce_one_prior"]["expected_policy"].startswith(
        build_data_plane_system_policy(policies["multi_nonce_one_prior"]["nonce"]) + "\n5."
    )


def test_golden_wrapping_and_utf8_spans() -> None:
    fixture = _load_golden()
    guard = NonSignedGuard(session_secret=fixture["hmac_nonces"]["raw_secret_utf8"].encode("utf-8"))

    for vec in fixture["wrapping_and_spans"]:
        audit = guard.protect_with_audit(
            vec["input_messages"],
            untrusted_user_doc=vec["untrusted_user_doc"],
            session_id=vec["session_id"],
            session_epoch=vec["session_epoch"],
            principal_id=vec["principal_id"],
            untrusted_char_spans=vec["untrusted_char_spans"],
        )
        assert audit["nonce"] == vec["expected_nonce"], vec["id"]
        assert audit["wrapped_count"] == vec["expected_wrapped_count"], vec["id"]
        assert audit["escaped_events"] == vec["expected_escaped_events"], vec["id"]
        assert audit["messages"] == vec["expected_messages"], vec["id"]
        assert audit["untrusted_char_spans"] == vec["expected_char_spans"], vec["id"]
        assert audit["untrusted_utf8_spans"] == vec["expected_utf8_spans"], vec["id"]

        # Standalone extractors agree 100%
        assert extract_untrusted_char_spans(audit["messages"], nonces=audit["nonce"]) == vec["expected_char_spans"]
        assert extract_untrusted_utf8_spans(audit["messages"], nonces=audit["nonce"]) == vec["expected_utf8_spans"]

        # Verify every UTF-8 byte interval slices to exact expected text and never empty
        decoded_slices: list[str] = []
        for entry in audit["untrusted_utf8_spans"]:
            raw_bytes = _resolve_target_text(audit["messages"], entry).encode("utf-8")
            for bs, be in entry["untrusted_utf8_spans"]:
                assert 0 <= bs < be <= len(raw_bytes), vec["id"]
                decoded_slices.append(raw_bytes[bs:be].decode("utf-8"))
        assert decoded_slices == vec["expected_span_texts"], vec["id"]

        # Verify explicit codepoint vs UTF-16 vs UTF-8 offset comparison table
        for cmp_entry in vec["expected_offset_comparison"]:
            target_text = _resolve_target_text(audit["messages"], cmp_entry)
            assert extract_text_untrusted_char_spans(target_text, nonces=audit["nonce"]) == cmp_entry["codepoint_spans"]
            assert extract_text_untrusted_utf8_spans(target_text, nonces=audit["nonce"]) == cmp_entry["utf8_spans"]


def test_golden_multi_nonce_history_spans() -> None:
    fixture = _load_golden()
    for vec in fixture["multi_nonce_history_spans"]:
        char_spans = extract_untrusted_char_spans(vec["messages"], nonces=vec["nonces"])
        utf8_spans = extract_untrusted_utf8_spans(vec["messages"], nonces=vec["nonces"])
        assert char_spans == vec["expected_char_spans"], vec["id"]
        assert utf8_spans == vec["expected_utf8_spans"], vec["id"]
        # System message (index 0) and empty tool message (index 3) must never appear
        assert all(entry["message_index"] not in (0, 3) for entry in utf8_spans)

        slices: list[str] = []
        for entry in utf8_spans:
            raw_bytes = _resolve_target_text(vec["messages"], entry).encode("utf-8")
            for bs, be in entry["untrusted_utf8_spans"]:
                assert 0 <= bs < be <= len(raw_bytes)
                slices.append(raw_bytes[bs:be].decode("utf-8"))
        assert slices == vec["expected_span_texts"], vec["id"]


def test_golden_untrusted_image_notices() -> None:
    fixture = _load_golden()
    guard = NonSignedGuard(session_secret=fixture["hmac_nonces"]["raw_secret_utf8"].encode("utf-8"))

    by_id: dict[str, dict[str, Any]] = {}
    for vec in fixture["untrusted_image_notices"]:
        audit = guard.protect_with_audit(
            vec["input_messages"],
            session_id=vec["session_id"],
            principal_id=vec["principal_id"],
            session_epoch=vec["session_epoch"],
            untrusted_image_indices=vec["untrusted_image_indices"],
        )
        assert audit["nonce"] == vec["expected_nonce"], vec["id"]
        assert audit["messages"] == vec["expected_messages"], vec["id"]
        by_id[vec["id"]] = audit

    # Verify multi-turn KV prefix stability across turns
    t1 = by_id["single-turn-untrusted-image"]["messages"]
    t2 = by_id["multi-turn-mixed-untrusted-then-trusted-image"]["messages"]
    t3 = by_id["multi-turn-untrusted-trusted-untrusted-images"]["messages"]
    assert t1[0] == t2[0] == t3[0]
    assert t1[1] == t2[1] == t3[1]
    assert t2[2] == t3[2]
    assert t2[3] == t3[3]


def test_golden_camel_gate_tool_calls() -> None:
    fixture = _load_golden()
    camel = fixture["camel_gate_tool_calls"]
    guard = NonSignedGuard(session_secret=fixture["hmac_nonces"]["raw_secret_utf8"].encode("utf-8"))

    allowed, blocked = guard.gate_tool_calls(
        camel["tool_calls"],
        allowed_tools=set(camel["allowed_tools"]),
    )
    assert allowed == camel["expected_allowed"]
    assert len(blocked) == len(camel["expected_blocked"])
    for got_entry, exp_entry in zip(blocked, camel["expected_blocked"], strict=True):
        assert isinstance(got_entry["ts"], str) and "T" in got_entry["ts"]
        assert {
            "id": got_entry["id"],
            "tool_name": got_entry["tool_name"],
            "blocked_reason": got_entry["blocked_reason"],
            "call": got_entry["call"],
        } == exp_entry

    allowed_empty, blocked_empty = guard.gate_tool_calls(camel["tool_calls"], allowed_tools=set())
    assert allowed_empty == []
    assert len(blocked_empty) == camel["empty_allowlist_expected_blocked_count"]

    for bad_allowed in camel["invalid_allowed_tools_type_error_inputs"]:
        with pytest.raises(TypeError, match="not str or bytes"):
            guard.gate_tool_calls([], allowed_tools=bad_allowed)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="not str or bytes"):
            guard.gate_tool_calls([], allowed_tools=bad_allowed.encode("utf-8"))  # type: ignore[arg-type]
