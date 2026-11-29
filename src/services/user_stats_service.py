"""Personal statistics shown on the user's "Thống kê của tôi" page.

Everything here is descriptive (what the profile did and how it was served);
the recommendation lists themselves never show these numbers.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.services.catalog_index import display_title


def _rows(result) -> list[dict]:
    return [dict(r._mapping) for r in result]


class UserStatsService:
    def __init__(self, db: Session):
        self.db = db

    def overview(self, user_id: int, days: int = 30) -> dict:
        db, p = self.db, {"u": user_id, "days": days}
        events = {r["event_type"]: r["n"] for r in _rows(db.execute(text(
            "SELECT event_type, COUNT(*) AS n FROM core.interactions WHERE user_id = :u GROUP BY event_type"), p))}
        span = dict(db.execute(text(
            "SELECT MIN(occurred_at) AS first_at, MAX(occurred_at) AS last_at, COUNT(DISTINCT movie_id) AS movies "
            "FROM core.interactions WHERE user_id = :u"), p).one()._mapping)

        # Latest rating of every movie (a re-rating replaces the previous one).
        ratings = _rows(db.execute(text(
            """
            WITH latest AS (
                SELECT DISTINCT ON (movie_id) movie_id, rating::float8 AS rating
                FROM core.interactions WHERE user_id = :u AND event_type = 'RATING'
                ORDER BY movie_id, occurred_at DESC, interaction_id DESC
            )
            SELECT rating, COUNT(*) AS n FROM latest GROUP BY rating ORDER BY rating DESC
            """), p))
        rated = sum(r["n"] for r in ratings)
        mean_rating = round(sum(r["rating"] * r["n"] for r in ratings) / rated, 2) if rated else None

        genres = _rows(db.execute(text(
            """
            WITH latest AS (
                SELECT DISTINCT ON (movie_id) movie_id, event_type, rating::float8 AS rating
                FROM core.interactions WHERE user_id = :u
                ORDER BY movie_id, occurred_at DESC, interaction_id DESC
            )
            SELECT g.name AS genre, COUNT(*) AS movies, COUNT(l.rating) AS rated,
                   ROUND(AVG(l.rating)::numeric, 2)::float8 AS avg_rating,
                   COUNT(*) FILTER (WHERE l.event_type = 'LIKE' OR l.rating >= 4) AS liked
            FROM latest l
            JOIN core.movie_genres mg ON mg.movie_id = l.movie_id
            JOIN core.genres g ON g.genre_id = mg.genre_id
            GROUP BY g.name ORDER BY movies DESC, g.name
            """), p))

        daily = _rows(db.execute(text(
            """
            WITH days AS (
                SELECT generate_series(CURRENT_DATE - (:days - 1), CURRENT_DATE, INTERVAL '1 day')::date AS day
            )
            SELECT d.day, COUNT(i.interaction_id) AS interactions,
                   COUNT(i.interaction_id) FILTER (WHERE i.event_type = 'RATING') AS ratings
            FROM days d
            LEFT JOIN core.interactions i ON i.user_id = :u AND i.occurred_at::date = d.day
            GROUP BY d.day ORDER BY d.day
            """), p))

        sessions = dict(db.execute(text(
            """
            SELECT COUNT(*) AS sessions,
                   COALESCE(SUM(interaction_count), 0) AS interactions,
                   ROUND(AVG(interaction_count)::numeric, 1)::float8 AS avg_interactions,
                   ROUND(AVG(EXTRACT(EPOCH FROM (last_interaction_at - started_at)) / 60.0)::numeric, 1)::float8
                       AS avg_minutes,
                   COALESCE(SUM(refresh_count), 0) AS refreshes,
                   COUNT(*) FILTER (WHERE refresh_count > 0) AS sessions_with_refresh
            FROM app.user_sessions WHERE user_id = :u
            """), p).one()._mapping)
        recent_sessions = _rows(db.execute(text(
            """
            SELECT session_id, status, started_at, last_interaction_at, ended_at, interaction_count,
                   positive_count, refresh_count,
                   ROUND((EXTRACT(EPOCH FROM (last_interaction_at - started_at)) / 60.0)::numeric, 1)::float8
                       AS minutes
            FROM app.user_sessions WHERE user_id = :u ORDER BY started_at DESC LIMIT 10
            """), p))

        requests = dict(db.execute(text(
            """
            SELECT (SELECT COUNT(*) FROM app.recommendation_logs
                     WHERE user_id = :u AND requested_at > NOW() - make_interval(days => :days)) AS requests,
                   (SELECT COUNT(DISTINCT li.movie_id) FROM app.recommendation_logs l
                     JOIN app.recommendation_log_items li ON li.request_id = l.request_id
                     WHERE l.user_id = :u AND l.requested_at > NOW() - make_interval(days => :days)) AS distinct_movies
            """), p).one()._mapping)
        engagement = _rows(db.execute(text(
            """
            SELECT li.pool_type, COUNT(*) AS impressions,
                   COUNT(*) FILTER (WHERE EXISTS (
                       SELECT 1 FROM core.interactions i
                       WHERE i.user_id = l.user_id AND i.movie_id = li.movie_id
                         AND i.created_at BETWEEN l.requested_at AND l.requested_at + INTERVAL '1 hour')) AS engaged
            FROM app.recommendation_logs l JOIN app.recommendation_log_items li ON li.request_id = l.request_id
            WHERE l.user_id = :u AND l.requested_at > NOW() - make_interval(days => :days)
            GROUP BY li.pool_type ORDER BY impressions DESC
            """), p))
        for row in engagement:
            row["engagement_rate"] = round(row["engaged"] / row["impressions"], 4) if row["impressions"] else 0.0

        library = dict(db.execute(text(
            """
            SELECT
              (SELECT COUNT(*) FROM app.collection_items ci JOIN app.collections c ON c.collection_id = ci.collection_id
                WHERE c.owner_user_id = :u AND c.kind = 'WATCHLIST') AS watchlist,
              (SELECT COUNT(*) FROM app.collection_items ci JOIN app.collections c ON c.collection_id = ci.collection_id
                WHERE c.owner_user_id = :u AND c.kind = 'FAVORITES') AS favorites,
              (SELECT COUNT(*) FROM app.collections WHERE owner_user_id = :u AND kind = 'CUSTOM') AS collections,
              (SELECT COUNT(*) FROM app.reviews WHERE user_id = :u) AS reviews
            """), p).one()._mapping)

        top_rated = _rows(db.execute(text(
            """
            WITH latest AS (
                SELECT DISTINCT ON (movie_id) movie_id, rating::float8 AS rating, occurred_at
                FROM core.interactions WHERE user_id = :u AND event_type = 'RATING'
                ORDER BY movie_id, occurred_at DESC, interaction_id DESC
            )
            SELECT l.movie_id, m.title, m.release_year, l.rating, l.occurred_at
            FROM latest l JOIN core.movies m ON m.movie_id = l.movie_id
            ORDER BY l.rating DESC, l.occurred_at DESC LIMIT 8
            """), p))
        for row in top_rated:
            row["display_title"] = display_title(row["title"])

        return {
            "user_id": user_id,
            "period_days": days,
            "totals": {"interactions": sum(events.values()), "movies": span["movies"] or 0,
                       "first_at": span["first_at"], "last_at": span["last_at"], "by_event": events,
                       "rated_movies": rated, "mean_rating": mean_rating},
            "ratings": ratings,
            "genres": genres,
            "daily": daily,
            "sessions": sessions,
            "recent_sessions": recent_sessions,
            "recommendations": {**requests, "engagement": engagement},
            "library": library,
            "top_rated": top_rated,
        }
