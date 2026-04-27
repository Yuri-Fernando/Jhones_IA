from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os

from api.routes import router
from app.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    for subdir in ["datasets", "models", "reports", "explanations"]:
        path = os.path.join(settings.storage_path, subdir)
        os.makedirs(path, exist_ok=True)
    logger.info("JhonesIA started. Storage directories ready.")
    yield
    logger.info("JhonesIA shutdown.")


app = FastAPI(
    title="JhonesIA - Agente de IA para Dados",
    description="Agente de IA para análise, limpeza, preparação, modelagem e insights de dados.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/", tags=["health"])
def root():
    return {
        "status": "ok",
        "service": "JhonesIA - Agente de IA para Dados",
        "version": "1.0.0",
    }
