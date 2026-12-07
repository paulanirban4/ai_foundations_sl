from threading import Lock

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, StringConstraints
from typing import Annotated


class ChatHistory:
    def __init__(self, agent):
        self.agent = agent
        self.messages = []
        self.lock = Lock()

    def ask(self, question):
        with self.lock:
            messages = self.messages + [{"role": "user", "content": question}]
            result = self.agent.invoke({"messages": messages})
            answer = result["messages"][-1].content
            self.messages = result["messages"]
            return answer

    def clear(self):
        with self.lock:
            self.messages = []


class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("")
def chat(body: ChatRequest, request: Request):
    return {"answer": request.app.state.chat.ask(body.question)}


@router.delete("/history", status_code=204)
def clear_history(request: Request):
    request.app.state.chat.clear()
    return Response(status_code=204)
