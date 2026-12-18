import logging
from math import ceil

from fastapi import APIRouter, HTTPException, Request
from groq import APIConnectionError, APIStatusError, APITimeoutError

from src.models import ChatRequest
from src.reliability import daily_quota_error, retry_after

router = APIRouter()
logger = logging.getLogger(__name__)


def provider_failure(exc):
    status = getattr(exc, "status_code", None)
    logger.warning("Chat provider failed: %s, status=%s", type(exc).__name__, status)
    headers = {}
    delay = retry_after(exc)
    if delay is not None:
        headers["Retry-After"] = str(ceil(delay))
    if status == 429:
        message = ("Daily model quota exhausted. Try again after the quota resets."
                   if daily_quota_error(exc) else "Model rate limit reached. Please try again later.")
        return HTTPException(429, message, headers=headers)
    if isinstance(exc, APITimeoutError) or status in (408, 504):
        return HTTPException(504, "The model timed out. Please try again.", headers=headers)
    if isinstance(exc, APIConnectionError) or status in (500, 502, 503):
        return HTTPException(503, "The model is temporarily unavailable.", headers=headers)
    return HTTPException(502, "The model could not complete the request.")


@router.post("/chat/")
def chat(request: ChatRequest, app_request: Request):
    try:
        result = app_request.app.state.rag_pipeline(request.query)
        return {
            "response": result["answer"],
            "sources": [source["excerpt"] for source in result["sources"]],
        }
    except (APIConnectionError, APIStatusError) as exc:
        raise provider_failure(exc) from exc
    except Exception as exc:
        logger.error("Chat pipeline failed: %s", type(exc).__name__)
        raise HTTPException(500, "Unable to process the question.") from exc


@router.get("/health")
def health(request: Request):
    if not callable(getattr(request.app.state, "rag_pipeline", None)):
        raise HTTPException(503, "Pipeline unavailable")
    return {"status": "ready"}
