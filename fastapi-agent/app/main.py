from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI

from .chat import ChatHistory, router


def create_app(agent_factory=None):
    @asynccontextmanager
    async def lifespan(app):
        if agent_factory is None:
            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
            from .agent import build_agent

            agent = build_agent()
        else:
            agent = agent_factory()
        app.state.chat = ChatHistory(agent)
        yield

    app = FastAPI(title="LangChain Chat Agent", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
