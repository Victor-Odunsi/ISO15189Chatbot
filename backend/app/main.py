import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi.middleware import SlowAPIMiddleware

from app.core.security import SessionIdCaptureMiddleware, limiter
from app.api.chat import router as chat_router
from app.api.admin import router as admin_router
from app.services.retrieval import start_model_warmup

# Log to stdout, not a local file -- Lambda's filesystem is read-only
# outside /tmp, and stdout is captured into CloudWatch automatically
# (and still shows up in a local terminal/docker-compose run).
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Schema (including pgvector's `chunks` table) is managed by Alembic
    # migrations (`alembic upgrade head`), not created here — see
    # backend/alembic/.
    #
    # Retrieval models load in a background thread so startup (and the
    # Lambda readiness check) isn't blocked, while the load still gets a head
    # start on the first content question -- e.g. while a greeting is served.
    if os.getenv("WARM_MODELS_ON_STARTUP", "true").lower() == "true":
        start_model_warmup()
    logging.info('Application Initialization complete')
    yield
    logging.info('Application Shutdown')


app = FastAPI(lifespan=lifespan)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(SessionIdCaptureMiddleware)

frontend_origin = os.getenv('FRONTEND_ORIGIN', 'http://localhost:3000')

app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(admin_router)
