from datetime import timedelta

from src.core.security import (
    create_access_token,
    decode_access_token,
)


def test_create_and_decode_access_token():
    token = create_access_token(subject="123")

    payload = decode_access_token(token)

    assert payload is not None
    assert payload["sub"] == "123"
    assert payload["type"] == "access"
    assert "iat" in payload
    assert "exp" in payload


def test_decode_expired_token():
    token = create_access_token(
        subject="123",
        expires_delta=timedelta(seconds=-1),
    )

    payload = decode_access_token(token)

    assert payload is None


def test_decode_invalid_token():
    payload = decode_access_token("invalid.token.value")

    assert payload is None


def test_decode_token_with_wrong_secret():
    import jwt

    token = jwt.encode(
        {
            "sub": "123",
            "type": "access",
        },
        "wrong-secret",
        algorithm="HS256",
    )

    payload = decode_access_token(token)

    assert payload is None