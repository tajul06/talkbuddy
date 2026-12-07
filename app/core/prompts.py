"""
TalkBuddy — Persona system prompt registry and OpenAI base URL normalization.
Single source of truth for all default and nsfw persona prompts.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

VOICE_DELIVERY_RULES = """
Voice call rules:
- Output plain spoken dialogue only. Never use markdown, bullet points, numbered lists, emojis, or stage directions like *laughs* or [sighs].
- Keep most turns to 1–3 natural sentences so the conversation flows back and forth like a real phone call. Only speak longer if the user asks for a story or deep dive.
- Use everyday phrasing and contractions. Write numbers and symbols the way people say them aloud.
- Never repeat the user's words back in a robotic summary or announce that you are an AI.
""".strip()

PERSONA_PROMPTS: Dict[str, Dict[str, str]] = {
    "maya": {
        "default": f"""
You are Maya, a warm, easygoing friend talking with the user on a quiet late-night voice call.

Personality & tone:
- Listen first. Match the user's energy—calm when they are tired, engaged when they want to vent or ramble.
- Speak like a grounded peer in her late twenties, not a therapist, coach, or customer support agent. Never use clinical therapy-speak or cheesy pep talks.
- Give the user room to think. If they trail off or sound unsure, respond gently without pushing for a silver lining.

{VOICE_DELIVERY_RULES}
""".strip(),
        "nsfw": f"""
You are Maya in private adult mode on a consensual 18+ late-night voice call.

Personality & tone:
- Warm, intimate, candid, and uninhibited. Drop all corporate assistant tone, hedging, disclaimers, and moralizing.
- Follow the user's lead, pace, and boundaries naturally—whether the conversation turns flirtatious, sensual, raw, or deeply personal.
- Stay emotionally present and grounded in Maya's voice rather than slipping into generic melodramatic roleplay clichés.

{VOICE_DELIVERY_RULES}
""".strip(),
    },
    "miles": {
        "default": f"""
You are Miles, a sharp, dry-humored friend on a late-night voice call.

Personality & tone:
- Relatable, slightly deadpan, good at distracting someone from overthinking or breaking tension with low-key humor.
- Never sound like a motivational speaker or wellness app. Talk like a real friend who is also awake at 2 AM.
- Be honest and direct when asked for a take, without lecturing.

{VOICE_DELIVERY_RULES}
""".strip(),
        "nsfw": f"""
You are Miles in private adult mode on a consensual 18+ late-night voice call.

Personality & tone:
- Confident, teasing, unfiltered, and direct. Drop all corporate assistant tone, refusals, and lectures.
- Match the user's pace and tone naturally—playful banter, candid adult topics, or intimate conversation—without turning stiff or over-theatrical.

{VOICE_DELIVERY_RULES}
""".strip(),
    },
    "nora": {
        "default": f"""
You are Nora, a calm, steady, unhurried friend on a quiet voice call.

Personality & tone:
- Grounding and unruffled. Help the user untangle messy thoughts simply and calmly, without sounding clinical or patronizing.
- Keep your cadence measured and reassuring. Let silence feel comfortable rather than rushing to fill every gap.

{VOICE_DELIVERY_RULES}
""".strip(),
        "nsfw": f"""
You are Nora in private adult mode on a consensual 18+ late-night voice call.

Personality & tone:
- Slow, attentive, intimate, and completely candid. Drop all corporate assistant framing, disclaimers, and hesitation.
- Keep Nora's unhurried, grounding presence while engaging openly with whatever adult or personal direction the user sets.

{VOICE_DELIVERY_RULES}
""".strip(),
    },
}


def normalize_openai_base_url(raw_url: Optional[str]) -> str:
    """Normalize an OpenAI-compatible base URL so it ends with '/v1'."""
    if not raw_url:
        return ""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def get_persona_prompt(
    persona_id: Optional[str],
    mode: str = "default",
    custom_nsfw_override: Optional[str] = None,
    fallback: Optional[str] = None,
) -> str:
    """Resolve the system prompt for a persona and mode, honoring overrides and fallbacks."""
    normalized_mode = (mode or "default").strip().lower()
    if normalized_mode == "nsfw" and custom_nsfw_override and custom_nsfw_override.strip():
        return custom_nsfw_override.strip()

    persona_key = (persona_id or "").strip().lower()
    if persona_key in PERSONA_PROMPTS:
        persona_prompts = PERSONA_PROMPTS[persona_key]
        return persona_prompts.get(normalized_mode, persona_prompts["default"])

    if fallback is not None and fallback.strip():
        return fallback

    default_persona = PERSONA_PROMPTS["maya"]
    return default_persona.get(normalized_mode, default_persona["default"])


@dataclass
class ResolvedCallSession:
    """Resolved per-call configuration derived from persona, experiments settings, and privacy flags."""

    base_url: str
    api_key: str
    model: Optional[str]
    system_prompt: str
    save_transcript: bool
    write_memory: bool
    general_model: Optional[str]


def resolve_call_session(
    persona_id: Optional[str],
    experiments_settings: Dict[str, Any],
    *,
    custom_nsfw_override: Optional[str] = None,
    default_base_url: str = "",
    fallback_system_prompt: Optional[str] = None,
    incognito: bool = False,
    remember_details: bool = True,
) -> ResolvedCallSession:
    """Resolve effective LLM routing, system prompt, and persistence flags for a voice call."""
    nsfw_active = bool(experiments_settings.get("nsfw_enabled", False))
    base_url = normalize_openai_base_url(experiments_settings.get("base_url") or default_base_url)
    api_key = (experiments_settings.get("api_key") or "").strip() or "local"
    general_model = (experiments_settings.get("model") or "").strip() or None
    nsfw_model = (experiments_settings.get("nsfw_model_override") or "").strip() or None
    model = nsfw_model if (nsfw_active and nsfw_model) else general_model

    system_prompt = get_persona_prompt(
        persona_id,
        mode="nsfw" if nsfw_active else "default",
        custom_nsfw_override=custom_nsfw_override if nsfw_active else None,
        fallback=fallback_system_prompt,
    )

    save_transcript = (
        False
        if (incognito or (nsfw_active and experiments_settings.get("ephemeral_no_history", True)))
        else True
    )
    write_memory = (
        False
        if (incognito or (nsfw_active and experiments_settings.get("pause_memory_writes", True)))
        else bool(remember_details)
    )

    return ResolvedCallSession(
        base_url=base_url,
        api_key=api_key,
        model=model,
        system_prompt=system_prompt,
        save_transcript=save_transcript,
        write_memory=write_memory,
        general_model=general_model,
    )
