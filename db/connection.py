import json
import os
import asyncpg
from dotenv import load_dotenv
from pgvector.asyncpg import register_vector

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:root@localhost:5433/RAG")

# single connection pool shared across the app — created at startup, closed at shutdown
pool: asyncpg.Pool | None = None


async def _init_connection(conn: asyncpg.Connection):
    """Runs once per pooled connection. Registers two type codecs so Python
    code never touches raw wire formats:
      - vector <-> plain list[float] (without this, every query touching
        `embedding` would need manual '[0.1,0.2,...]' string parsing)
      - jsonb <-> plain dict (without this, `metadata` comes back as a raw
        JSON string instead of an already-parsed dict)."""
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await register_vector(conn)
    await conn.set_type_codec(
        "jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog", format="text",
    )


async def init_db():
    global pool
    pool = await asyncpg.create_pool(DATABASE_URL, init=_init_connection)
    async with pool.acquire() as conn:
        from db.models import CREATE_TABLES_SQL
        await conn.execute(CREATE_TABLES_SQL)


async def close_db():
    await pool.close()


async def get_db():
    """FastAPI dependency — borrows a connection from the pool for one request."""
    async with pool.acquire() as conn:
        yield conn
