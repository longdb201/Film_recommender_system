from pydantic import BaseModel, ConfigDict, Field


class RegisterRequest(BaseModel):
    email: str
    password: str = Field(min_length=8)
    display_name: str | None = None
    gender: str | None = None
    age_group: int | None = None
    occupation_code: int | None = None
    zip_code: str | None = None


class LoginRequest(BaseModel):
    email: str
    password: str


class AccountResponse(BaseModel):
    user_id: int
    email: str

    model_config = ConfigDict(from_attributes=True)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserResponse(BaseModel):
    user_id: int
    display_name: str | None = None
    gender: str | None = None
    age_group: int | None = None
    occupation_code: int | None = None
    zip_code: str | None = None
    email: str | None = None
    role: str | None = None
    profile: dict | None = None

    model_config = ConfigDict(from_attributes=True)