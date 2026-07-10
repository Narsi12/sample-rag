import asyncpg
from fastapi import APIRouter, Depends, HTTPException, status

from db.connection import get_db
from state.schema import UserCreate

router = APIRouter()


@router.post("/user", status_code=status.HTTP_201_CREATED)
async def user_creation(user: UserCreate, conn: asyncpg.Connection = Depends(get_db)):
    existing = await conn.fetchrow("SELECT id FROM users WHERE email = $1", user.email)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    row = await conn.fetchrow(
        "INSERT INTO users (email, password) VALUES ($1, $2) RETURNING id, email",
        user.email,
        user.password,
    )

    return {"msg": "User Created Successfully", "id": row["id"], "email": row["email"]}
