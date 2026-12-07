"""TalkBuddy — Unit tests for persona prompt registry and URL normalization."""

import pytest

from app.core.prompts import (
    PERSONA_PROMPTS,
    VOICE_DELIVERY_RULES,
    get_persona_prompt,
    normalize_openai_base_url,
)


def test_persona_prompts_structure_and_voice_rules():
    assert set(PERSONA_PROMPTS.keys()) == {"maya", "miles", "nora"}
    assert VOICE_DELIVERY_RULES
    for persona_id, modes in PERSONA_PROMPTS.items():
        assert set(modes.keys()) == {"default", "nsfw"}, f"Unexpected modes for {persona_id}"
        assert modes["default"] != modes["nsfw"]
        for mode_name, prompt_text in modes.items():
            assert isinstance(prompt_text, str)
            assert len(prompt_text.strip()) > 0
            assert VOICE_DELIVERY_RULES in prompt_text, (
                f"{persona_id}.{mode_name} missing VOICE_DELIVERY_RULES"
            )


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (None, ""),
        ("", ""),
        ("   ", ""),
        ("/", ""),
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434/v1"),
        ("http://127.0.0.1:11434/", "http://127.0.0.1:11434/v1"),
        ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/v1"),
        ("http://127.0.0.1:11434/v1/", "http://127.0.0.1:11434/v1"),
        ("  http://localhost:8080///  ", "http://localhost:8080/v1"),
    ],
)
def test_normalize_openai_base_url(raw_url, expected):
    assert normalize_openai_base_url(raw_url) == expected


def test_get_persona_prompt_default_and_nsfw():
    for persona_id in ("maya", "miles", "nora"):
        assert get_persona_prompt(persona_id) == PERSONA_PROMPTS[persona_id]["default"]
        assert get_persona_prompt(persona_id, mode="default") == PERSONA_PROMPTS[persona_id]["default"]
        assert get_persona_prompt(persona_id, mode="nsfw") == PERSONA_PROMPTS[persona_id]["nsfw"]

    assert get_persona_prompt("  Maya ", mode="NSFW") == PERSONA_PROMPTS["maya"]["nsfw"]


def test_get_persona_prompt_custom_nsfw_override():
    custom = "Custom adult voice prompt."
    assert (
        get_persona_prompt("maya", mode="nsfw", custom_nsfw_override=f"  {custom}  ")
        == custom
    )
    # Blank override falls back to built-in nsfw prompt
    assert (
        get_persona_prompt("miles", mode="nsfw", custom_nsfw_override="   ")
        == PERSONA_PROMPTS["miles"]["nsfw"]
    )
    # Override does not apply in default mode
    assert (
        get_persona_prompt("nora", mode="default", custom_nsfw_override=custom)
        == PERSONA_PROMPTS["nora"]["default"]
    )


def test_get_persona_prompt_unknown_persona_fallback():
    fallback = "Custom fallback prompt"
    assert get_persona_prompt("unknown", fallback=fallback) == fallback
    assert get_persona_prompt(None, fallback=fallback) == fallback
    assert get_persona_prompt("", fallback=fallback) == fallback

    # Without explicit fallback, defaults to Maya
    assert get_persona_prompt("unknown") == PERSONA_PROMPTS["maya"]["default"]
    assert get_persona_prompt("unknown", mode="nsfw") == PERSONA_PROMPTS["maya"]["nsfw"]
    # Unknown persona in nsfw mode with custom_nsfw_override still honors override
    assert (
        get_persona_prompt("unknown", mode="nsfw", custom_nsfw_override="Override", fallback=fallback)
        == "Override"
    )


def test_get_persona_prompt_unknown_mode_falls_back_to_default():
    assert get_persona_prompt("miles", mode="unknown_mode") == PERSONA_PROMPTS["miles"]["default"]
