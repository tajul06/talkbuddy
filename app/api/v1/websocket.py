"""
TalkBuddy — WebSocket endpoint for real-time bidirectional voice streaming.

Protocol:
  - Binary frames: raw PCM audio (client: 16kHz 16-bit mono; server: 24kHz 16-bit mono)
  - Text frames: JSON control messages (see ws_messages.py)

Features:
  - Live VAD-based speech detection
  - STT → LLM → TTS pipelined streaming
  - Instant barge-in interruption
  - Session management with conversation history
"""

import asyncio
import json
from typing import Any, Dict, List, Optional
import uuid

import anyio
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed

from app.core.config import settings
from app.core.constants import VAD_END, VAD_FRAME_SAMPLES, VAD_START
from app.core.logging import get_logger
from app.core.prompts import ResolvedCallSession, resolve_call_session
from app.pipeline.orchestrator import PipelineOrchestrator
from app.schemas import ws_messages
from app.services.llm_service import LLMService
from app.services.session_service import ChatMessage, SessionState, session_service
from app.services.stt_service import STTService
from app.services.tts_service import TTSService
from app.services.vad_service import VADService
from app.utils.audio_ops import float32_to_pcm16, pcm16_to_float32

logger = get_logger()
router = APIRouter()

# Services initialized by main.py
vad_service: VADService = None
stt_service: STTService = None
llm_service: LLMService = None
tts_service: TTSService = None


def init_services(vad: VADService, stt: STTService, llm: LLMService, tts: TTSService) -> None:
    """Called by main.py to inject service instances."""
    global vad_service, stt_service, llm_service, tts_service
    vad_service = vad
    stt_service = stt
    llm_service = llm
    tts_service = tts


def _build_resume_context(transcript: Dict[str, Any], max_turns: int = 10) -> str:
    """Format a resumed session's summary and recent turns for system prompt injection."""
    parts: List[str] = []
    summary_text = transcript.get("summary_text")
    if summary_text:
        parts.append(f"Summary of previous session: {summary_text}")

    turns = [
        m for m in transcript.get("messages", [])
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    if turns:
        recent = turns[-max_turns:]
        formatted = "\n".join(f"- {m['role']}: {m['content']}" for m in recent)
        parts.append(f"Recent turns from previous session:\n{formatted}")

    return "\n\n".join(parts)


@router.websocket("/voice/stream")
async def voice_stream(websocket: WebSocket):
    """
    Full-duplex WebSocket endpoint.

    Client sends:
      - JSON init message first
      - Binary frames: 16kHz 16-bit PCM audio (512-sample chunks = 1024 bytes each)
      - JSON interrupt message to trigger barge-in

    Server sends:
      - JSON control messages (vad_state, transcript, agent_state, llm_chunk, interrupted, turn_end)
      - Binary frames: 24kHz 16-bit PCM audio chunks
    """
    await websocket.accept()

    session_id: Optional[str] = None
    user_id: str = "default_user"
    voice: str = settings.tts.voice
    init_msg: Optional[ws_messages.WsInitMessage] = None
    resolved: Optional[ResolvedCallSession] = None
    has_custom_base_url = False
    session: Optional[SessionState] = None
    orchestrator: Optional[PipelineOrchestrator] = None
    audio_sender_task: Optional[asyncio.Task] = None
    opening_task: Optional[asyncio.Task] = None
    pending_db_tasks: set[asyncio.Task] = set()
    closing = False

    db_service = session_service.db
    memory_service = session_service.memory_service
    memory_worker = session_service.memory_worker

    async def _safe_send_json(payload: Dict[str, Any]) -> None:
        if closing:
            return
        try:
            await websocket.send_json(payload)
        except (WebSocketDisconnect, ConnectionClosed, RuntimeError):
            pass

    def _track_db_task(coro) -> None:
        task = asyncio.create_task(coro)
        pending_db_tasks.add(task)
        task.add_done_callback(pending_db_tasks.discard)

    try:
        # Wait for init message
        init_raw = await websocket.receive_text()
        try:
            init_msg = ws_messages.WsInitMessage.model_validate_json(init_raw)
        except Exception as e:
            await websocket.send_json(ws_messages.make_error("INVALID_INIT", str(e)))
            await websocket.close()
            return

        # Determine user_id (default if not provided)
        user_id = init_msg.user_id or "default_user"

        experiments_settings: Dict[str, Any] = {}
        custom_nsfw_override: Optional[str] = None
        if db_service and db_service.is_connected:
            experiments_settings = await db_service.get_experiments_settings()
            if init_msg.persona_id:
                custom_nsfw_override = await db_service.get_nsfw_prompt_override(init_msg.persona_id)

        has_custom_base_url = bool((experiments_settings.get("base_url") or "").strip())
        resolved = resolve_call_session(
            init_msg.persona_id,
            experiments_settings,
            custom_nsfw_override=custom_nsfw_override,
            default_base_url=settings.llm.api_url,
            fallback_system_prompt=init_msg.system_prompt,
            incognito=init_msg.incognito,
            remember_details=init_msg.remember_details,
        )

        # Get or create session (ephemeral / incognito sessions stay strictly in memory)
        if not resolved.save_transcript:
            session = SessionState(
                session_id=init_msg.session_id or str(uuid.uuid4()),
                system_prompt=resolved.system_prompt,
                user_id=user_id,
            )
        else:
            session = session_service.get_or_create(
                init_msg.session_id,
                system_prompt=resolved.system_prompt,
                user_id=user_id,
                persist=False,
            )
            session.system_prompt = resolved.system_prompt
            session.history[0] = ChatMessage(role="system", content=resolved.system_prompt)

            if db_service and db_service.is_connected:
                await db_service.create_session(
                    session.session_id,
                    user_id,
                    persona_id=init_msg.persona_id,
                    persona_name=init_msg.persona_name,
                )

        session_id = session.session_id

        # Inject resumed session summary/transcript into initial system context if requested
        if init_msg.resume_from_session_id and db_service and db_service.is_connected:
            transcript = await db_service.get_session_transcript(init_msg.resume_from_session_id)
            if transcript is None:
                logger.debug(
                    f"Resume session {init_msg.resume_from_session_id} not found; starting clean session"
                )
            else:
                resume_context = _build_resume_context(transcript)
                if resume_context:
                    base_prompt = session.history[0].content if session.history else session.system_prompt
                    combined = f"{base_prompt}\n\n### Resumed Session Context:\n{resume_context}"
                    session.system_prompt = combined
                    session.history[0] = ChatMessage(role="system", content=combined)

        # Override voice if provided
        if init_msg.voice:
            voice = init_msg.voice

        # Confirm session ready
        await websocket.send_json({
            "type": "session",
            "session_id": session_id,
            "voice": voice,
        })

        logger.info(f"WebSocket session {session_id} connected")

        assistant_chunks: List[str] = []
        speaking_turns_pending = 0
        deferred_listening = False

        # Create pipeline orchestrator with callbacks
        def on_state_change(state: str):
            nonlocal speaking_turns_pending, deferred_listening
            if state == "SPEAKING":
                speaking_turns_pending += 1
                deferred_listening = False
            elif state == "LISTENING" and speaking_turns_pending > 0:
                deferred_listening = True
                return
            if not closing:
                asyncio.create_task(_safe_send_json(ws_messages.make_agent_state(state)))

        def on_vad_event(state: str, probability: float):
            if not closing:
                asyncio.create_task(_safe_send_json(ws_messages.make_vad_state(state, probability)))

        def on_transcript(text: str):
            session.add_message("user", text)
            if resolved.save_transcript and db_service and db_service.is_connected:
                _track_db_task(db_service.add_message(session_id, "user", text))
            if not closing:
                asyncio.create_task(_safe_send_json(ws_messages.make_transcript(text)))

        def on_llm_chunk(token: str):
            assistant_chunks.append(token)
            if not closing:
                asyncio.create_task(_safe_send_json(ws_messages.make_llm_chunk(token)))

        def on_interrupted():
            nonlocal speaking_turns_pending, deferred_listening
            speaking_turns_pending = 0
            deferred_listening = False
            assistant_chunks.clear()
            if not closing:
                asyncio.create_task(_safe_send_json(ws_messages.make_interrupted()))

        if resolved.save_transcript and memory_service is not None:
            history_provider = lambda: session.get_context(
                memory_service=memory_service,
                include_long_term_facts=resolved.write_memory,
            )
        else:
            history_provider = lambda: session.get_context()

        orchestrator_llm_kwargs: Dict[str, Any] = {}
        if has_custom_base_url or resolved.model is not None:
            orchestrator_llm_kwargs["llm_base_url"] = resolved.base_url
            orchestrator_llm_kwargs["llm_api_key"] = resolved.api_key
            orchestrator_llm_kwargs["llm_model"] = resolved.model

        orchestrator = PipelineOrchestrator(
            vad=vad_service,
            stt=stt_service,
            llm=llm_service,
            tts=tts_service,
            on_state_change=on_state_change,
            on_transcript=on_transcript,
            on_llm_chunk=on_llm_chunk,
            on_interrupted=on_interrupted,
            on_vad_event=on_vad_event,
            conversation_history_provider=history_provider,
            tts_speed=init_msg.tts_speed,
            vad_min_silence_ms=init_msg.vad_min_silence_ms,
            allow_barge_in=init_msg.allow_barge_in,
            **orchestrator_llm_kwargs,
        )

        # Start audio sender coroutine
        async def send_audio_loop():
            """Consume TTS audio from orchestrator and send as binary frames."""
            nonlocal speaking_turns_pending, deferred_listening
            try:
                async for audio_float32 in orchestrator.audio_output_stream():
                    if audio_float32 is None:
                        full_reply = "".join(assistant_chunks).strip()
                        assistant_chunks.clear()
                        if speaking_turns_pending > 0:
                            speaking_turns_pending -= 1
                        if full_reply:
                            session.add_message("assistant", full_reply)
                            if resolved.save_transcript and db_service and db_service.is_connected:
                                _track_db_task(db_service.add_message(session_id, "assistant", full_reply))
                            await _safe_send_json(ws_messages.make_turn_end())
                        if speaking_turns_pending == 0 and deferred_listening:
                            deferred_listening = False
                            await _safe_send_json(ws_messages.make_agent_state("LISTENING"))
                        continue

                    # Convert 24kHz float32 → 16-bit PCM
                    audio_pcm16 = float32_to_pcm16(audio_float32)
                    await websocket.send_bytes(audio_pcm16)
            except (WebSocketDisconnect, ConnectionClosed, RuntimeError):
                pass
            except Exception as e:
                logger.error(f"Audio sender error: {e}")

        audio_sender_task = asyncio.create_task(send_audio_loop())

        if init_msg.opening_text:
            opening_task = asyncio.create_task(
                orchestrator.speak_text(init_msg.opening_text, voice=voice)
            )

        # Main receiver loop
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message and message["text"] is not None:
                # JSON control message
                try:
                    msg_dict = json.loads(message["text"])
                    msg_type = msg_dict.get("type")

                    if msg_type == "ping":
                        await websocket.send_json({"type": "pong"})

                    elif msg_type == "interrupt":
                        logger.debug("Client requested interrupt")
                        orchestrator.interrupt()

                    else:
                        logger.warning(f"Unknown message type: {msg_type}")

                except json.JSONDecodeError as e:
                    await websocket.send_json(ws_messages.make_error("INVALID_JSON", str(e)))

            elif "bytes" in message and message["bytes"] is not None:
                # Binary audio frame (16kHz 16-bit PCM)
                audio_bytes = message["bytes"]

                # Expect 512 samples × 2 bytes = 1024 bytes per frame
                if len(audio_bytes) != VAD_FRAME_SAMPLES * 2:
                    logger.warning(f"Unexpected frame size: {len(audio_bytes)} bytes (expected 1024)")
                    continue

                # Convert to float32 for VAD
                audio_pcm16 = np.frombuffer(audio_bytes, dtype=np.int16)
                audio_float32 = pcm16_to_float32(audio_pcm16)

                # Debug: log audio level
                max_amp = np.max(np.abs(audio_float32))
                if max_amp > 0.01:
                    logger.debug(f"Audio frame received, max amplitude: {max_amp:.3f}")

                # Feed to pipeline (VAD → STT → LLM → TTS)
                await orchestrator.process_audio_chunk(audio_float32)

    except WebSocketDisconnect:
        logger.info(f"WebSocket session {session_id} disconnected")

    except ConnectionClosed:
        logger.info(f"WebSocket session {session_id} connection closed")

    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await _safe_send_json(ws_messages.make_error("SERVER_ERROR", str(e)))

    finally:
        closing = True

        with anyio.CancelScope(shield=True):
            if orchestrator:
                orchestrator.interrupt()  # Stop any ongoing generation

            if opening_task and not opening_task.done():
                opening_task.cancel()
                try:
                    await opening_task
                except asyncio.CancelledError:
                    pass

            if audio_sender_task and not audio_sender_task.done():
                audio_sender_task.cancel()
                try:
                    await audio_sender_task
                except asyncio.CancelledError:
                    pass

            try:
                if pending_db_tasks:
                    await asyncio.gather(*list(pending_db_tasks), return_exceptions=True)

                if resolved is not None and resolved.save_transcript and session is not None:
                    if db_service and db_service.is_connected:
                        await db_service.end_session(session_id)
                    if memory_worker:
                        history_dicts = [
                            {"role": m.role, "content": m.content}
                            for m in session.history[1:]
                        ]
                        if history_dicts:
                            memory_llm_kwargs: Dict[str, Any] = {}
                            if has_custom_base_url or resolved.general_model is not None:
                                memory_llm_kwargs["base_url"] = resolved.base_url
                                memory_llm_kwargs["api_key"] = resolved.api_key
                                memory_llm_kwargs["model"] = resolved.general_model
                            await memory_worker.run_memory_tasks(
                                session_id,
                                user_id,
                                history_dicts,
                                extract_facts=resolved.write_memory,
                                **memory_llm_kwargs,
                            )
            except Exception as e:
                logger.error(f"Error during WebSocket session {session_id} cleanup: {e}")

            try:
                await websocket.close()
            except Exception:
                pass

        logger.info(f"WebSocket session {session_id} cleaned up")
