"""ORM models of product features: profiles, lists, reviews, notifications, search log."""

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Identity,
    Integer,
    Numeric,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base

_NOW = text("NOW()")


class AccountProfile(Base):
    """A viewing profile of an account; every profile is its own core.users row."""

    __tablename__ = "account_profiles"
    __table_args__ = {"schema": "auth"}

    profile_id: Mapped[int] = mapped_column(BigInteger, Identity(always=False), primary_key=True)
    account_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("auth.accounts.account_id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), nullable=False, unique=True
    )
    name: Mapped[str] = mapped_column(String(60), nullable=False)
    is_kids: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    avatar_color: Mapped[str] = mapped_column(
        String(20), nullable=False, default="indigo", server_default=text("'indigo'")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)


class Collection(Base):
    __tablename__ = "collections"
    __table_args__ = {"schema": "app"}

    collection_id: Mapped[int] = mapped_column(BigInteger, Identity(always=False), primary_key=True)
    owner_user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    is_public: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    is_featured: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)


class CollectionItem(Base):
    __tablename__ = "collection_items"
    __table_args__ = {"schema": "app"}

    collection_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("app.collections.collection_id", ondelete="CASCADE"), primary_key=True
    )
    movie_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="CASCADE"), primary_key=True
    )
    note: Mapped[str | None] = mapped_column(String(300))
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)


class Review(Base):
    __tablename__ = "reviews"
    __table_args__ = {"schema": "app"}

    review_id: Mapped[int] = mapped_column(BigInteger, Identity(always=False), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), nullable=False
    )
    movie_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="CASCADE"), nullable=False
    )
    rating: Mapped[Decimal | None] = mapped_column(Numeric(2, 1))
    title: Mapped[str | None] = mapped_column(String(150))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    has_spoiler: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="VISIBLE",
                                        server_default=text("'VISIBLE'"))
    moderation_note: Mapped[str | None] = mapped_column(String(300))
    helpful_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    report_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)


class ReviewVote(Base):
    __tablename__ = "review_votes"
    __table_args__ = {"schema": "app"}

    review_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("app.reviews.review_id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)


class ReviewReport(Base):
    __tablename__ = "review_reports"
    __table_args__ = {"schema": "app"}

    review_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("app.reviews.review_id", ondelete="CASCADE"), primary_key=True
    )
    reporter_user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), primary_key=True
    )
    reason: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)


class Notification(Base):
    __tablename__ = "notifications"
    __table_args__ = {"schema": "app"}

    notification_id: Mapped[int] = mapped_column(BigInteger, Identity(always=False), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(30), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    body: Mapped[str | None] = mapped_column(Text)
    movie_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="SET NULL")
    )
    link: Mapped[str | None] = mapped_column(String(300))
    is_read: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)


class SearchLog(Base):
    __tablename__ = "search_logs"
    __table_args__ = {"schema": "app"}

    search_id: Mapped[int] = mapped_column(BigInteger, Identity(always=False), primary_key=True)
    user_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="SET NULL")
    )
    query: Mapped[str] = mapped_column(String(200), nullable=False)
    normalized_query: Mapped[str] = mapped_column(String(200), nullable=False)
    filters: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )
    result_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    corrected_query: Mapped[str | None] = mapped_column(String(200))
    searched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)
