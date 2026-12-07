"""
TalkBuddy — FastAPI application factory.
Handles app lifespan, service initialization, CORS, and router registration.
"""

from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.api import experiments
from app.api.v1 import health, text_rest, voice_rest, sessions, config, websocket, memories
from app.services.vad_service import VADService
from app.services.stt_service import STTEngine, STTManager, STTService
from app.services.whisper_cpp_service import WhisperCppService
from app.services.llm_service import LLMService
from app.services.tts_service import TTSService
from app.services.db_service import SQLiteService
from app.services.memory_service import MemoryService
from app.services.memory_worker import MemoryWorker
from app.services.session_service import session_service
from app.utils.executor import shutdown_executors

logger = get_logger()


# Global service instances
vad_service: VADService = None
stt_service: Optional[STTManager] = None
llm_service: LLMService = None
tts_service: TTSService = None
db_service: Optional[SQLiteService] = None
memory_service: Optional[MemoryService] = None
memory_worker: Optional[MemoryWorker] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Handles startup and shutdown tasks.
    """
    global vad_service, stt_service, llm_service, tts_service
    global db_service, memory_service, memory_worker

    # Startup
    setup_logging(settings.server.log_level)
    logger.info("TalkBuddy starting up...")
    logger.info(f"LLM server URL: {settings.llm.api_url}")
    logger.info(f"Server listening on {settings.server.host}:{settings.server.port}")

    # Initialize SQLite database service before STT so persisted engine can be loaded
    db_service = SQLiteService(settings.database)
    db_service.initialize()
    initial_stt_engine: STTEngine = "whisper"
    if db_service.is_connected:
        logger.info("SQLite database service initialized")
        await db_service.ensure_user("default_user")
        exp_settings = await db_service.get_experiments_settings()
        raw_engine = exp_settings.get("stt_engine", "whisper")
        if raw_engine in ("whisper", "parakeet"):
            initial_stt_engine = raw_engine

    # Initialize AI services
    logger.info("Initializing AI services...")

    vad_service = VADService(settings.vad)
    vad_service.initialize()

    logger.info(f"Initializing STTManager (engine={initial_stt_engine})...")
    stt_service = STTManager(settings.stt, initial_engine=initial_stt_engine)
    await stt_service.initialize()

    llm_service = LLMService(settings.llm)
    llm_service.initialize()

    tts_service = TTSService(settings.tts)
    tts_service.initialize()

    # Initialize Memory Service and Worker
    memory_service = MemoryService(
        db=db_service,
        default_system_prompt=settings.llm.system_prompt,
        default_user_id="default_user",
    )
    memory_worker = MemoryWorker(llm=llm_service, db=db_service)

    # Wire database and memory services into SessionService
    session_service.db = db_service
    session_service.memory_service = memory_service
    session_service.memory_worker = memory_worker

    # Pass services to endpoint modules
    text_rest.init_services(llm_service, tts_service)
    voice_rest.init_services(stt_service, llm_service, tts_service)
    websocket.init_services(vad_service, stt_service, llm_service, tts_service)
    memories.init_services(db_service, memory_service)
    sessions.init_services(db_service)
    experiments.init_services(db_service, stt_service)
    logger.info("All services initialized successfully")

    yield

    # Shutdown
    logger.info("TalkBuddy shutting down...")

    if db_service:
        db_service.close()
    if vad_service:
        vad_service.shutdown()
    if stt_service:
        await stt_service.shutdown()
    if llm_service:
        await llm_service.shutdown()
    if tts_service:
        tts_service.shutdown()

    shutdown_executors()
    logger.info("All services shut down")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        FastAPI: Configured FastAPI application instance
    """
    app = FastAPI(
        title="TalkBuddy",
        description="Real-time conversational voice agent with local AI models",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(health.router, prefix="/api/v1", tags=["health"])
    app.include_router(text_rest.router, prefix="/api/v1", tags=["text"])
    app.include_router(voice_rest.router, prefix="/api/v1", tags=["voice"])
    app.include_router(websocket.router, prefix="/api/v1", tags=["websocket"])
    app.include_router(sessions.router, prefix="/api/v1", tags=["sessions"])
    app.include_router(config.router, prefix="/api/v1", tags=["config"])
    app.include_router(memories.router, prefix="/api/v1", tags=["memories"])
    app.include_router(experiments.router, prefix="/api", tags=["experiments"])

    return app


# Application instance
app = create_app()