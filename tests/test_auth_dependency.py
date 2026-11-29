
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from src.api.dependencies.auth import get_current_user
from src.models.user import User


@pytest.fixture
def mock_db():
    return MagicMock()


@pytest.fixture
def mock_credentials():
    credentials = MagicMock()
    credentials.credentials = "valid-token"
    return credentials


@pytest.fixture
def mock_user():
    user = MagicMock(spec=User)
    user.user_id = 123
    user.display_name = "Test User"
    return user


def test_missing_credentials(mock_db):
    with pytest.raises(HTTPException) as exc:
        get_current_user(
            credentials=None,
            db=mock_db,
        )

    assert exc.value.status_code == 401


@patch("src.api.dependencies.auth.decode_access_token")
def test_invalid_token(mock_decode, mock_db, mock_credentials):
    mock_decode.return_value = None

    with pytest.raises(HTTPException) as exc:
        get_current_user(mock_credentials, mock_db)

    assert exc.value.status_code == 401


@patch("src.api.dependencies.auth.decode_access_token")
def test_invalid_user_id(mock_decode, mock_db, mock_credentials):
    mock_decode.return_value = {"sub": "invalid"}

    with pytest.raises(HTTPException) as exc:
        get_current_user(mock_credentials, mock_db)

    assert exc.value.status_code == 401


@patch("src.api.dependencies.auth.UserRepository")
@patch("src.api.dependencies.auth.AccountRepository")
@patch("src.api.dependencies.auth.decode_access_token")
def test_account_not_found(
    mock_decode,
    mock_account_repo,
    mock_user_repo,
    mock_db,
    mock_credentials,
):
    mock_decode.return_value = {"sub": "123"}

    mock_account_repo.return_value.get_by_user_id.return_value = None

    with pytest.raises(HTTPException) as exc:
        get_current_user(mock_credentials, mock_db)

    assert exc.value.status_code == 401
    mock_user_repo.return_value.get_by_id.assert_not_called()


@patch("src.api.dependencies.auth.UserRepository")
@patch("src.api.dependencies.auth.AccountRepository")
@patch("src.api.dependencies.auth.decode_access_token")
def test_inactive_account(
    mock_decode,
    mock_account_repo,
    mock_user_repo,
    mock_db,
    mock_credentials,
):
    mock_decode.return_value = {"sub": "123"}

    account = MagicMock()
    account.is_active = False

    mock_account_repo.return_value.get_by_user_id.return_value = account

    with pytest.raises(HTTPException) as exc:
        get_current_user(mock_credentials, mock_db)

    assert exc.value.status_code == 401
    mock_user_repo.return_value.get_by_id.assert_not_called()


@patch("src.api.dependencies.auth.UserRepository")
@patch("src.api.dependencies.auth.AccountRepository")
@patch("src.api.dependencies.auth.decode_access_token")
def test_user_not_found(
    mock_decode,
    mock_account_repo,
    mock_user_repo,
    mock_db,
    mock_credentials,
):
    mock_decode.return_value = {"sub": "123"}

    account = MagicMock()
    account.is_active = True

    mock_account_repo.return_value.get_by_user_id.return_value = account
    mock_user_repo.return_value.get_by_id.return_value = None

    with pytest.raises(HTTPException) as exc:
        get_current_user(mock_credentials, mock_db)

    assert exc.value.status_code == 401


@patch("src.api.dependencies.auth.UserRepository")
@patch("src.api.dependencies.auth.AccountRepository")
@patch("src.api.dependencies.auth.decode_access_token")
def test_get_current_user_success(
    mock_decode,
    mock_account_repo,
    mock_user_repo,
    mock_db,
    mock_credentials,
    mock_user,
):
    mock_decode.return_value = {"sub": "123"}

    account = MagicMock()
    account.is_active = True

    mock_account_repo.return_value.get_by_user_id.return_value = account
    mock_user_repo.return_value.get_by_id.return_value = mock_user

    result = get_current_user(mock_credentials, mock_db)

    assert result is mock_user

    mock_decode.assert_called_once_with("valid-token")
    mock_account_repo.return_value.get_by_user_id.assert_called_once_with(123)
    mock_user_repo.return_value.get_by_id.assert_called_once_with(123)
