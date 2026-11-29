"""Reviews with spoiler tags, helpful votes, reports and moderation."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.models.movie import Movie
from src.models.product import Review, ReviewReport, ReviewVote
from src.services.notification_service import NotificationService


class ReviewError(ValueError):
    pass


def _row(r, viewer_user_id) -> dict:
    return {
        "review_id": r.review_id, "movie_id": r.movie_id, "user_id": r.user_id, "author": r.author,
        "rating": None if r.rating is None else float(r.rating), "title": r.title, "content": r.content,
        "has_spoiler": r.has_spoiler, "status": r.status, "moderation_note": r.moderation_note,
        "helpful_count": r.helpful_count, "report_count": r.report_count,
        "created_at": r.created_at, "updated_at": r.updated_at,
        "is_mine": viewer_user_id is not None and r.user_id == viewer_user_id,
        "voted": bool(getattr(r, "voted", False)),
        "movie_title": getattr(r, "movie_title", None),
    }


class ReviewService:
    def __init__(self, db: Session):
        self.db = db

    def upsert(self, user_id: int, movie_id: int, *, content: str, rating: float | None = None,
               title: str | None = None, has_spoiler: bool = False) -> tuple[Review, bool]:
        """Create or update the user's review; returns (review, rating_changed)."""
        if self.db.get(Movie, movie_id) is None:
            raise ReviewError("Phim không tồn tại")
        content = (content or "").strip()
        if not content:
            raise ReviewError("Nội dung đánh giá không được để trống")
        if rating is not None and (rating < 0.5 or rating > 5 or abs(rating * 2 - round(rating * 2)) > 1e-9):
            raise ReviewError("Điểm phải từ 0,5 đến 5 theo bước 0,5")
        review = self.db.scalar(select(Review).where(Review.user_id == user_id, Review.movie_id == movie_id))
        previous = None if review is None or review.rating is None else float(review.rating)
        if review is None:
            review = Review(user_id=user_id, movie_id=movie_id, content=content)
            self.db.add(review)
        review.content = content[:5000]
        review.title = (title or "").strip()[:150] or None
        review.rating = rating
        review.has_spoiler = has_spoiler
        review.updated_at = datetime.now(timezone.utc)
        self.db.commit()
        return review, rating is not None and rating != previous

    def delete_own(self, user_id: int, movie_id: int) -> bool:
        review = self.db.scalar(select(Review).where(Review.user_id == user_id, Review.movie_id == movie_id))
        if review is None:
            return False
        self.db.delete(review)
        self.db.commit()
        return True

    def list_for_movie(self, movie_id: int, viewer_user_id: int | None, *, sort: str = "recent",
                       offset: int = 0, limit: int = 20) -> dict:
        order = "r.helpful_count DESC, r.created_at DESC" if sort == "helpful" else "r.created_at DESC"
        rows = self.db.execute(text(
            f"""
            SELECT r.*, COALESCE(u.display_name, 'Người dùng ' || r.user_id) AS author,
                   EXISTS (SELECT 1 FROM app.review_votes v WHERE v.review_id = r.review_id AND v.user_id = :v) AS voted
            FROM app.reviews r JOIN core.users u ON u.user_id = r.user_id
            WHERE r.movie_id = :m AND (r.status = 'VISIBLE' OR r.user_id = :v)
            ORDER BY (r.user_id = :v) DESC, {order}
            OFFSET :o LIMIT :l
            """
        ), {"m": movie_id, "v": viewer_user_id or -1, "o": offset, "l": limit}).all()
        summary = self.db.execute(text(
            "SELECT COUNT(*), AVG(rating::float8) FROM app.reviews WHERE movie_id = :m AND status = 'VISIBLE'"),
            {"m": movie_id}).one()
        return {"items": [_row(r, viewer_user_id) for r in rows], "total": int(summary[0]),
                "average_rating": None if summary[1] is None else round(float(summary[1]), 2)}

    def mine(self, user_id: int) -> list[dict]:
        rows = self.db.execute(text(
            """
            SELECT r.*, COALESCE(u.display_name, '') AS author, FALSE AS voted, m.title AS movie_title
            FROM app.reviews r JOIN core.users u ON u.user_id = r.user_id JOIN core.movies m ON m.movie_id = r.movie_id
            WHERE r.user_id = :u ORDER BY r.updated_at DESC
            """), {"u": user_id}).all()
        return [_row(r, user_id) for r in rows]

    def toggle_helpful(self, review_id: int, user_id: int) -> dict:
        review = self.db.get(Review, review_id)
        if review is None or review.status != "VISIBLE":
            raise ReviewError("Đánh giá không tồn tại")
        if review.user_id == user_id:
            raise ReviewError("Không thể bình chọn cho đánh giá của chính mình")
        vote = self.db.get(ReviewVote, (review_id, user_id))
        if vote is None:
            self.db.add(ReviewVote(review_id=review_id, user_id=user_id))
            review.helpful_count += 1
            voted = True
        else:
            self.db.delete(vote)
            review.helpful_count = max(review.helpful_count - 1, 0)
            voted = False
        self.db.commit()
        return {"voted": voted, "helpful_count": review.helpful_count}

    def report(self, review_id: int, user_id: int, reason: str) -> int:
        review = self.db.get(Review, review_id)
        if review is None:
            raise ReviewError("Đánh giá không tồn tại")
        if review.user_id == user_id:
            raise ReviewError("Không thể báo cáo đánh giá của chính mình")
        if self.db.get(ReviewReport, (review_id, user_id)) is None:
            self.db.add(ReviewReport(review_id=review_id, reporter_user_id=user_id,
                                     reason=(reason or "Không phù hợp").strip()[:200]))
            review.report_count += 1
            self.db.commit()
        return review.report_count

    # ---------------------------------------------------------------- admin
    def admin_list(self, *, status: str | None = None, reported_only: bool = False, q: str | None = None,
                   offset: int = 0, limit: int = 50) -> dict:
        conditions = ["TRUE"]
        params: dict = {"o": offset, "l": limit}
        if status:
            conditions.append("r.status = :s")
            params["s"] = status
        if reported_only:
            conditions.append("r.report_count > 0")
        if q:
            conditions.append("(r.content ILIKE :q OR m.title ILIKE :q OR u.display_name ILIKE :q)")
            params["q"] = f"%{q}%"
        where = " AND ".join(conditions)
        rows = self.db.execute(text(
            f"""
            SELECT r.*, COALESCE(u.display_name, 'Người dùng ' || r.user_id) AS author, FALSE AS voted,
                   m.title AS movie_title,
                   (SELECT string_agg(rr.reason, ' | ') FROM app.review_reports rr WHERE rr.review_id = r.review_id)
                       AS reasons,
                   COUNT(*) OVER () AS total
            FROM app.reviews r JOIN core.users u ON u.user_id = r.user_id JOIN core.movies m ON m.movie_id = r.movie_id
            WHERE {where}
            ORDER BY r.report_count DESC, r.created_at DESC OFFSET :o LIMIT :l
            """
        ), params).all()
        items = []
        for r in rows:
            item = _row(r, None)
            item["report_reasons"] = r.reasons
            items.append(item)
        return {"items": items, "total": int(rows[0].total) if rows else 0}

    def moderate(self, review_id: int, status: str, note: str | None = None) -> Review:
        review = self.db.get(Review, review_id)
        if review is None:
            raise ReviewError("Đánh giá không tồn tại")
        if status not in ("VISIBLE", "HIDDEN"):
            raise ReviewError("Trạng thái không hợp lệ")
        changed = review.status != status
        review.status = status
        review.moderation_note = (note or "").strip()[:300] or None
        if status == "VISIBLE":
            review.report_count = 0
            self.db.execute(text("DELETE FROM app.review_reports WHERE review_id = :r"), {"r": review_id})
        if changed and status == "HIDDEN":
            NotificationService(self.db).notify(
                review.user_id, "REVIEW_MODERATED", "Một đánh giá của bạn đã bị ẩn",
                review.moderation_note or "Đánh giá vi phạm quy định cộng đồng.",
                movie_id=review.movie_id, link=f"/movies/{review.movie_id}")
        self.db.commit()
        return review

    def admin_delete(self, review_id: int) -> bool:
        review = self.db.get(Review, review_id)
        if review is None:
            return False
        self.db.delete(review)
        self.db.commit()
        return True
