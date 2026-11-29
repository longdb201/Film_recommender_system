from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.api.dependencies.auth import get_current_account, get_current_user
from src.core.database import get_db
from src.core.security import create_access_token
from src.models.account import Account
from src.models.user import User
from src.repositories.account_repository import AccountRepository
from src.schemas.api import ProfileIn, ProfilePatch
from src.schemas.auth import (
    RegisterRequest,
    LoginRequest,
    AccountResponse,
    TokenResponse,
    UserResponse,
)
from src.services.profile_service import ProfileError, ProfileService
from src.services.auth_service import (
    AuthService,
    AuthenticationError,
)

router = APIRouter()


@router.post(
    "/register",
    response_model=AccountResponse,
    status_code=status.HTTP_201_CREATED,
)
def register(
    request: RegisterRequest,
    db: Session = Depends(get_db),
):
    auth_service = AuthService(db)

    try:
        account = auth_service.register(
            email=request.email,
            password=request.password,
            display_name=request.display_name,
            gender=request.gender,
            age_group=request.age_group,
            occupation_code=request.occupation_code,
            zip_code=request.zip_code,
        )

        return account

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )


@router.post(
    "/login",
    response_model=TokenResponse,
)
def login(
    request: LoginRequest,
    db: Session = Depends(get_db),
):
    auth_service = AuthService(db)

    try:
        account = auth_service.login(
            email=request.email,
            password=request.password,
        )

        access_token = create_access_token(
            subject=str(account.user_id)
        )

        return TokenResponse(
            access_token=access_token,
        )

    except AuthenticationError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )


@router.get(
    "/me",
    response_model=UserResponse,
)
def get_me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    account = AccountRepository(db).get_by_user_id(current_user.user_id)
    profile = ProfileService(db).by_user(current_user.user_id)
    return UserResponse(
        user_id=current_user.user_id,
        display_name=current_user.display_name,
        gender=current_user.gender,
        age_group=current_user.age_group,
        occupation_code=current_user.occupation_code,
        zip_code=current_user.zip_code,
        email=account.email if account else None,
        role=account.role if account else None,
        profile=_profile_out(profile, current_user.user_id) if profile else None,
    )


# ---------------------------------------------------------------- profiles
def _profile_out(profile, current_user_id: int) -> dict:
    return {"profile_id": profile.profile_id, "user_id": profile.user_id, "name": profile.name,
            "is_kids": profile.is_kids, "is_primary": profile.is_primary, "avatar_color": profile.avatar_color,
            "is_current": profile.user_id == current_user_id}


@router.get("/profiles")
def list_profiles(account: Account = Depends(get_current_account), current_user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    return [_profile_out(p, current_user.user_id) for p in ProfileService(db).list(account)]


@router.post("/profiles", status_code=status.HTTP_201_CREATED)
def create_profile(request: ProfileIn, account: Account = Depends(get_current_account),
                   current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    try:
        profile = ProfileService(db).create(account, name=request.name, is_kids=request.is_kids,
                                            avatar_color=request.avatar_color)
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return _profile_out(profile, current_user.user_id)


@router.patch("/profiles/{profile_id}")
def update_profile(profile_id: int, request: ProfilePatch, account: Account = Depends(get_current_account),
                   current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    try:
        profile = ProfileService(db).update(account, profile_id, **request.model_dump(exclude_unset=True))
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return _profile_out(profile, current_user.user_id)


@router.delete("/profiles/{profile_id}")
def delete_profile(profile_id: int, account: Account = Depends(get_current_account),
                   current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    service = ProfileService(db)
    try:
        target = service._owned(account, profile_id)
        if target.user_id == current_user.user_id:
            raise ProfileError("Hãy chuyển sang hồ sơ khác trước khi xóa hồ sơ đang dùng")
        service.delete(account, profile_id)
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"deleted": profile_id}


@router.post("/profiles/{profile_id}/switch", response_model=TokenResponse)
def switch_profile(profile_id: int, account: Account = Depends(get_current_account), db: Session = Depends(get_db)):
    """Issue a token for another profile of the same account."""
    try:
        _, token = ProfileService(db).switch(account, profile_id)
    except ProfileError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return TokenResponse(access_token=token)