from pathlib import Path
from unittest.mock import Mock

import pytest

from matrix_caller_verifier.challenge import ChallengeSpec, RuleValidationError, validate_rule
from matrix_caller.speech.base import PromptPack


def test_single_two_digit_input_cannot_pass_existing_validator():
    with pytest.raises(RuleValidationError, match="distinct"):
        validate_rule("a*7+13", ChallengeSpec({"a": 2}, (3, 3)))


def test_two_two_digit_inputs_are_spoken_as_separate_groups():
    pack = PromptPack({f"digit_{value}": bytes([value, 42]) for value in range(10)}, rate=16_000)
    clips = (b"\x01*\x02*", b"\x00*\x03*")
    gap = bytes(16_000 * PromptPack.INPUT_GAP_MS // 1000 * 2)
    assert pack.challenge(("12", "03")) == gap.join(clips)
    assert pack.challenge(("12",)) == clips[0]
    validate_rule("3*a+b+7", ChallengeSpec({"a": 2, "b": 2}, (3, 3)))


def test_service_plan_refuses_mismatched_scope_before_contacting_matrix(tmp_path):
    from matrix_caller.config import ConfigError, load_settings
    from matrix_caller.service import ProfileBinding, plan_service

    settings = load_settings({
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org", "room_id": "!room:example.org",
                                 "device_id": "DEV", "rtc_mode": "native"}},
        "default_recipient": "owner",
        "rtc": {"server_name": "example.org", "origin": "https://matrix.example.org:8448",
                "sfu_url": "wss://matrix.example.org:8448/livekit/sfu", "assignment_file": "rtc-native/room.json"},
        "auth": {"verifier": "none"},
    })
    binding = ProfileBinding(tmp_path, tmp_path / "plugin-data" / "matrix-caller")
    text_env = {"MATRIX_ALLOWED_ROOMS": "!room:example.org", "MATRIX_E2EE_MODE": "required",
                "MATRIX_ALLOWED_USERS": "@owner:example.org"}
    with pytest.raises(ConfigError):
        plan_service(binding, settings, {}, text_env)
