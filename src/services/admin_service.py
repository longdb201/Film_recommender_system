"""Administration: dashboard statistics and account management."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.models.account import Account
from src.services.catalog_index import display_title


class AdminError(ValueError):
    pass


def _rows(result) -> list[dict]:
    return [dict(r._mapping) for r in result]


class StatsService:
    def __init__(self, db: Session):
        self.db = db

    def dashboard(self, days: int = 30) -> dict:
        db, p = self.db, {"days": days}
        totals = dict(db.execute(text(
            """
            SELECT
              (SELECT COUNT(*) FROM core.users WHERE user_type = 'MOVIELENS') AS movielens_users,
              (SELECT COUNT(*) FROM auth.accounts) AS accounts,
              (SELECT COUNT(*) FROM auth.accounts WHERE NOT is_active) AS locked_accounts,
              (SELECT COUNT(*) FROM auth.account_profiles) AS profiles,
              (SELECT COUNT(*) FROM auth.account_profiles WHERE is_kids) AS kids_profiles,
              (SELECT COUNT(*) FROM core.movies) AS movies,
              (SELECT COUNT(*) FROM core.movies WHERE is_hidden) AS hidden_movies,
              (SELECT COUNT(*) FROM core.movies WHERE source_movie_id IS NULL) AS app_movies,
              (SELECT COUNT(*) FROM core.interactions WHERE source = 'MOVIELENS') AS movielens_interactions,
              (SELECT COUNT(*) FROM core.interactions WHERE source = 'APP') AS app_interactions,
              (SELECT COUNT(*) FROM core.interactions WHERE source <> 'MOVIELENS'
                 AND created_at > NOW() - INTERVAL '1 day') AS interactions_24h,
              (SELECT COUNT(*) FROM app.reviews) AS reviews,
              (SELECT COUNT(*) FROM app.reviews WHERE status = 'HIDDEN') AS hidden_reviews,
              (SELECT COUNT(*) FROM app.reviews WHERE report_count > 0 AND status = 'VISIBLE') AS reported_reviews,
              (SELECT COUNT(*) FROM app.collections WHERE kind = 'CUSTOM') AS collections,
              (SELECT COUNT(*) FROM app.user_sessions WHERE status = 'ACTIVE') AS active_sessions,
              (SELECT COUNT(*) FROM app.recommendation_logs) AS recommendation_requests,
              (SELECT COUNT(*) FROM app.search_logs WHERE searched_at > NOW() - make_interval(days => :days))
                 AS searches
            """), p).one()._mapping)

        daily = _rows(db.execute(text(
            """
            WITH days AS (
                SELECT generate_series(CURRENT_DATE - (:days - 1), CURRENT_DATE, INTERVAL '1 day')::date AS day
            )
            SELECT d.day,
              (SELECT COUNT(*) FROM core.interactions i WHERE i.source <> 'MOVIELENS'
                 AND i.created_at::date = d.day) AS interactions,
              (SELECT COUNT(*) FROM app.recommendation_logs l WHERE l.requested_at::date = d.day) AS recommendations,
              (SELECT COUNT(*) FROM app.search_logs s WHERE s.searched_at::date = d.day) AS searches,
              (SELECT COUNT(*) FROM auth.accounts a WHERE a.created_at::date = d.day) AS new_accounts
            FROM days d ORDER BY d.day
            """), p))

        variants = _rows(db.execute(text(
            """
            SELECT variant, COUNT(*) AS requests, ROUND(AVG(latency_ms)::numeric, 1) AS avg_latency_ms,
                   ROUND((percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms))::numeric, 1) AS p95_latency_ms
            FROM app.recommendation_logs WHERE requested_at > NOW() - make_interval(days => :days)
            GROUP BY variant ORDER BY requests DESC
            """), p))

        engagement = _rows(db.execute(text(
            """
            SELECT li.pool_type, COUNT(*) AS impressions,
                   COUNT(*) FILTER (WHERE EXISTS (
                       SELECT 1 FROM core.interactions i
                       WHERE i.user_id = l.user_id AND i.movie_id = li.movie_id
                         AND i.created_at BETWEEN l.requested_at AND l.requested_at + INTERVAL '1 hour')) AS engaged
            FROM app.recommendation_logs l JOIN app.recommendation_log_items li ON li.request_id = l.request_id
            WHERE l.requested_at > NOW() - make_interval(days => :days)
            GROUP BY li.pool_type ORDER BY impressions DESC
            """), p))
        for row in engagement:
            row["engagement_rate"] = round(row["engaged"] / row["impressions"], 4) if row["impressions"] else 0.0

        top_searches = _rows(db.execute(text(
            """
            SELECT normalized_query AS query, COUNT(*) AS searches, ROUND(AVG(result_count)::numeric, 1) AS avg_results,
                   MAX(searched_at) AS last_searched
            FROM app.search_logs WHERE searched_at > NOW() - make_interval(days => :days)
            GROUP BY normalized_query ORDER BY searches DESC, last_searched DESC LIMIT 10
            """), p))
        zero_results = _rows(db.execute(text(
            """
            SELECT normalized_query AS query, COUNT(*) AS searches
            FROM app.search_logs WHERE result_count = 0 AND searched_at > NOW() - make_interval(days => :days)
            GROUP BY normalized_query ORDER BY searches DESC LIMIT 10
            """), p))
        top_movies = _rows(db.execute(text(
            """
            SELECT i.movie_id, m.title, COUNT(*) AS interactions,
                   COUNT(*) FILTER (WHERE i.event_type = 'RATING') AS ratings,
                   ROUND(AVG(i.rating)::numeric, 2) AS avg_rating
            FROM core.interactions i JOIN core.movies m ON m.movie_id = i.movie_id
            WHERE i.source = 'APP' AND i.created_at > NOW() - make_interval(days => :days)
            GROUP BY i.movie_id, m.title ORDER BY interactions DESC LIMIT 10
            """), p))
        for row in top_movies:
            row["display_title"] = display_title(row["title"])

        retention = dict(db.execute(text(
            """
            WITH cohort AS (
                SELECT account_id, created_at::date AS d0 FROM auth.accounts
                WHERE created_at > NOW() - INTERVAL '60 days'
            ), acts AS (
                SELECT p.account_id, i.created_at::date AS d FROM core.interactions i
                JOIN auth.account_profiles p ON p.user_id = i.user_id
                UNION
                SELECT p.account_id, l.requested_at::date FROM app.recommendation_logs l
                JOIN auth.account_profiles p ON p.user_id = l.user_id
            )
            SELECT COUNT(*) AS cohort,
                   COUNT(*) FILTER (WHERE EXISTS (SELECT 1 FROM acts a WHERE a.account_id = c.account_id
                                                  AND a.d >= c.d0 + 1)) AS returned_after_1d,
                   COUNT(*) FILTER (WHERE EXISTS (SELECT 1 FROM acts a WHERE a.account_id = c.account_id
                                                  AND a.d >= c.d0 + 7)) AS returned_after_7d
            FROM cohort c
            """)).one()._mapping)
        cohort = retention["cohort"] or 0
        retention["d1_rate"] = round(retention["returned_after_1d"] / cohort, 4) if cohort else None
        retention["d7_rate"] = round(retention["returned_after_7d"] / cohort, 4) if cohort else None

        pipeline = db.execute(text(
            "SELECT pipeline_run_id, dataset_id, activated_at, stats->>'n_users' AS n_users, "
            "stats->>'duration_seconds' AS duration_seconds FROM ml.pipeline_runs WHERE is_active")).one_or_none()
        jobs = _rows(db.execute(text(
            "SELECT job_type, status, COUNT(*) AS jobs FROM app.background_jobs "
            "WHERE created_at > NOW() - INTERVAL '1 day' GROUP BY job_type, status ORDER BY job_type")))
        return {
            "period_days": days,
            "totals": totals,
            "daily": daily,
            "variants": variants,
            "engagement": engagement,
            "top_searches": top_searches,
            "zero_result_searches": zero_results,
            "top_movies": top_movies,
            "retention": retention,
            "pipeline": None if pipeline is None else dict(pipeline._mapping),
            "jobs_24h": jobs,
        }


class AccountAdminService:
    def __init__(self, db: Session):
        self.db = db

    def list(self, *, q: str | None = None, role: str | None = None, active: bool | None = None,
             offset: int = 0, limit: int = 50) -> dict:
        rows = self.db.execute(text(
            """
            SELECT a.account_id, a.user_id, a.email, a.role, a.is_active, a.created_at, u.display_name,
                   (SELECT COUNT(*) FROM auth.account_profiles p WHERE p.account_id = a.account_id) AS profiles,
                   (SELECT COUNT(*) FROM core.interactions i JOIN auth.account_profiles p ON p.user_id = i.user_id
                     WHERE p.account_id = a.account_id) AS interactions,
                   (SELECT COUNT(*) FROM app.reviews r JOIN auth.account_profiles p ON p.user_id = r.user_id
                     WHERE p.account_id = a.account_id) AS reviews,
                   (SELECT MAX(i.created_at) FROM core.interactions i JOIN auth.account_profiles p
                     ON p.user_id = i.user_id WHERE p.account_id = a.account_id) AS last_active,
                   COUNT(*) OVER () AS total
            FROM auth.accounts a JOIN core.users u ON u.user_id = a.user_id
            WHERE (CAST(:q AS text) IS NULL OR a.email ILIKE :q OR u.display_name ILIKE :q)
              AND (CAST(:role AS text) IS NULL OR a.role = :role)
              AND (CAST(:active AS boolean) IS NULL OR a.is_active = :active)
            ORDER BY a.created_at DESC OFFSET :o LIMIT :l
            """), {"q": f"%{q}%" if q else None, "role": role, "active": active, "o": offset, "l": limit}).all()
        items = [dict(r._mapping) for r in rows]
        total = items[0]["total"] if items else 0
        for item in items:
            item.pop("total", None)
        return {"items": items, "total": total}

    def update(self, admin: Account, account_id: int, *, role: str | None = None, is_active: bool | None = None) -> dict:
        account = self.db.get(Account, account_id)
        if account is None:
            raise AdminError("Tài khoản không tồn tại")
        if account.account_id == admin.account_id and (is_active is False or (role and role != "ADMIN")):
            raise AdminError("Không thể tự khóa hoặc tự hạ quyền tài khoản của mình")
        if role is not None:
            if role not in ("USER", "ADMIN"):
                raise AdminError("Vai trò không hợp lệ")
            account.role = role
        if is_active is not None:
            account.is_active = is_active
        self.db.commit()
        return {"account_id": account.account_id, "role": account.role, "is_active": account.is_active}
