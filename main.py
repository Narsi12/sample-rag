from contextlib import asynccontextmanager
from fastapi import FastAPI
import uvicorn

from db.connection import init_db, close_db
from api.server import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield
    await close_db()


app = FastAPI(
    title="RAG POC",
    description="Upload documents, ask questions, get answers grounded in your data.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
