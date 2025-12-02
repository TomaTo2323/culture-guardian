from pydantic import BaseModel

class UserCreate(BaseModel):
    user_id: str
    race: str | None = None
    country: str | None = None
