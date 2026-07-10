import os
import asyncpg
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:root@localhost:5433/RAG")

# single connection pool shared across the app — created at startup, closed at shutdown
pool: asyncpg.Pool | None = None


async def init_db():
    global pool
    pool = await asyncpg.create_pool(DATABASE_URL)
    async with pool.acquire() as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        from db.models import CREATE_TABLES_SQL
        await conn.execute(CREATE_TABLES_SQL)


async def close_db():
    await pool.close()


async def get_db():
    """FastAPI dependency — borrows a connection from the pool for one request."""
    async with pool.acquire() as conn:
        yield conn
