from fastapi import FastAPI
from src.api import router
from contextlib import asynccontextmanager
from src.pipeline import run_pipeline
import logging


# Configure logging
logging.basicConfig(
    level=logging.INFO,  # Change to DEBUG for more details
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()  # Print logs to console
    ]
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing...")
    app.state.rag_pipeline = run_pipeline()
    logger.info("Pipeline initialized successfully.")
    yield

app = FastAPI(title="RAG Chatbot API", lifespan=lifespan)


# Middleware to log requests & responses
@app.middleware("http")
async def log_requests(request, call_next):
    logger.info(f"Incoming request: {request.method} {request.url}")
    response = await call_next(request)
    logger.info(f"Response status: {response.status_code}")
    return response

app.include_router(router)
