from src.core.security import (
    hash_password,
    verify_password,
)


def test_hash_password():
    password = "TestPassword123!"

    hashed = hash_password(password)

    assert hashed != password
    assert verify_password(password, hashed)


def test_different_passwords_have_different_hashes():
    password = "TestPassword123!"

    hash_1 = hash_password(password)
    hash_2 = hash_password(password)

    # Argon2 sử dụng salt ngẫu nhiên
    assert hash_1 != hash_2

    assert verify_password(password, hash_1)
    assert verify_password(password, hash_2)


def test_verify_wrong_password():
    hashed = hash_password("CorrectPassword123!")

    assert not verify_password(
        "WrongPassword123!",
        hashed,
    )


def test_hash_empty_password():
    import pytest

    with pytest.raises(ValueError):
        hash_password("")