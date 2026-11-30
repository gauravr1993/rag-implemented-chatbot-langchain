from fastapi import APIRouter, Request

from src.models import ChatRequest

router = APIRouter()


@router.post("/chat/")
def chat(request: ChatRequest, app_request: Request):
    rag_pipeline = app_request.app.state.rag_pipeline
    result = rag_pipeline(request.query)
    return {
        "response": result["answer"],
        "sources": [source["excerpt"] for source in result["sources"]],
    }
