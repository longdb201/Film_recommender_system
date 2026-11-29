"""In-app notifications (web; no e-mail infrastructure in this project)."""

from __future__ import annotations

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from src.models.product import Notification


class NotificationService:
    def __init__(self, db: Session):
        self.db = db

    def notify(self, user_id: int, kind: str, title: str, body: str | None = None,
               movie_id: int | None = None, link: str | None = None) -> Notification:
        item = Notification(user_id=user_id, kind=kind, title=title[:200], body=body, movie_id=movie_id, link=link)
        self.db.add(item)
        self.db.flush()
        return item

    def list(self, user_id: int, *, unread_only: bool = False, limit: int = 30) -> list[Notification]:
        stmt = select(Notification).where(Notification.user_id == user_id)
        if unread_only:
            stmt = stmt.where(Notification.is_read.is_(False))
        return list(self.db.scalars(stmt.order_by(Notification.notification_id.desc()).limit(limit)))

    def unread_count(self, user_id: int) -> int:
        return int(self.db.execute(
            text("SELECT COUNT(*) FROM app.notifications WHERE user_id = :u AND NOT is_read"), {"u": user_id}
        ).scalar())

    def mark_read(self, user_id: int, ids: list[int] | None = None) -> int:
        stmt = update(Notification).where(Notification.user_id == user_id, Notification.is_read.is_(False))
        if ids:
            stmt = stmt.where(Notification.notification_id.in_(ids))
        result = self.db.execute(stmt.values(is_read=True))
        self.db.commit()
        return result.rowcount or 0

    def notify_new_movie(self, movie_id: int) -> int:
        """Tell account holders whose taste matches the genres of a newly added movie."""
        movie = self.db.execute(text(
            "SELECT m.title, m.is_hidden, COALESCE(array_agg(g.name) FILTER (WHERE g.name IS NOT NULL), '{}') "
            "FROM core.movies m LEFT JOIN core.movie_genres mg ON mg.movie_id = m.movie_id "
            "LEFT JOIN core.genres g ON g.genre_id = mg.genre_id WHERE m.movie_id = :m GROUP BY m.movie_id"),
            {"m": movie_id}).one_or_none()
        if movie is None or movie[1]:
            return 0
        from src.services.catalog_index import display_title, movie_index_cache

        index = movie_index_cache.get(self.db)
        pos = index.pos.get(int(movie_id))
        kid_safe = bool(index.kid_safe[pos]) if pos is not None else False
        users = self.db.execute(text(
            """
            SELECT DISTINCT p.user_id
            FROM auth.account_profiles p
            JOIN auth.accounts a ON a.account_id = p.account_id AND a.is_active
            WHERE (NOT p.is_kids OR :kid_safe)
              AND NOT EXISTS (SELECT 1 FROM app.notifications n
                              WHERE n.user_id = p.user_id AND n.kind = 'NEW_MOVIE' AND n.movie_id = :m)
              AND (
                EXISTS (SELECT 1 FROM app.user_genre_preferences gp
                        JOIN core.movie_genres mg ON mg.genre_id = gp.genre_id AND mg.movie_id = :m
                        WHERE gp.user_id = p.user_id)
                OR EXISTS (SELECT 1 FROM app.user_genre_profiles up
                           JOIN ml.pipeline_runs r ON r.pipeline_run_id = up.pipeline_run_id AND r.is_active
                           JOIN core.movie_genres mg ON mg.genre_id = up.genre_id AND mg.movie_id = :m
                           WHERE up.user_id = p.user_id AND up.status = 'INTERESTED')
              )
            """
        ), {"m": movie_id, "kid_safe": kid_safe}).scalars().all()
        title = display_title(movie[0])
        genres = ", ".join(movie[2][:3])
        for user_id in users:
            self.notify(user_id, "NEW_MOVIE", f"Phim mới: {title}",
                        f"Vừa được thêm vào hệ thống, thuộc thể loại bạn quan tâm ({genres}).",
                        movie_id=movie_id, link=f"/movies/{movie_id}")
        self.db.commit()
        return len(users)

    def notify_personalized(self, user_id: int) -> bool:
        """After the first fold-in: the user's list is now personalised."""
        has_profile = self.db.execute(
            text("SELECT 1 FROM auth.account_profiles WHERE user_id = :u"), {"u": user_id}).scalar()
        if not has_profile:
            return False
        self.notify(user_id, "PERSONALIZED", "Gợi ý của bạn đã được cá nhân hóa",
                    "Hệ thống đã học từ những đánh giá đầu tiên của bạn. Xem ngay danh sách mới!", link="/")
        self.db.commit()
        return True
