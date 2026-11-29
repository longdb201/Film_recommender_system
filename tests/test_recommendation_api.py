"""Integration tests: API + database + active pipeline snapshot."""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import inspect, text

from src.core.database import engine
from src.models import Base
from src.recommendation.config import RecommenderConfig, Variant
from src.services.interaction_processing import InteractionInput, InteractionProcessor
from src.services.job_service import JobService
from src.services.recommendation_service import RecommendationService
from src.workers.background import run_one

STAR_WARS, EMPIRE, JEDI, MATRIX, TERMINATOR = 260, 1196, 1210, 2571, 1240


def test_orm_matches_database_schema():
    insp = inspect(engine)
    for table in Base.metadata.tables.values():
        db_columns = {c["name"] for c in insp.get_columns(table.name, schema=table.schema)}
        assert {c.name for c in table.columns} == db_columns, table.fullname


def test_cold_start_user_flow(api_client, app_user, engine_ready, db_session):
    headers = app_user["headers"]

    # 1. Brand-new user: no history -> COLD_START generation, a session is opened.
    first = api_client.get("/api/v1/recommendations", headers=headers)
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["strategy"] == "COLD_START"
    assert len(body["items"]) == 10
    assert body["session"]["created"] is True
    active = RecommenderConfig.from_dict(db_session.execute(
        text("SELECT parameters FROM ml.pipeline_runs WHERE is_active")).scalar())
    assert body["weights"] == {"alpha": 1.0, "beta": 0.0, "gamma": round(active.ranking.gamma, 4)}
    assert any(item["pool_type"] == "EXPLORATION" for item in body["items"])

    # 2. Rate movies in the current session.
    response = api_client.post("/api/v1/interactions/batch", headers=headers, json={"items": [
        {"movie_id": m, "event_type": "RATING", "rating": 5} for m in (STAR_WARS, EMPIRE, JEDI, MATRIX, TERMINATOR)
    ]})
    assert response.status_code == 201, response.text
    recorded = response.json()
    assert all(item["attached"] for item in recorded["items"])
    assert recorded["session_id"] == body["session"]["session_id"]
    assert recorded["refreshes"] >= 1
    assert "REFRESH_USER" in recorded["background_jobs"]  # 5 ratings: leave cold start

    # 3. Recommendations adapt within the session (no retraining).
    after = api_client.get("/api/v1/recommendations", headers=headers).json()
    assert after["session"]["interaction_count"] == 5
    assert after["weights"]["beta"] > 0
    assert after["session"]["session_version"] > body["session"]["session_version"]
    rated = {STAR_WARS, EMPIRE, JEDI, MATRIX, TERMINATOR}
    assert not rated & {item["movie"]["movie_id"] for item in after["items"]}
    assert any(item["is_new_since_last"] for item in after["items"])

    # 4. Background job: fold-in turns the cold-start user into a personalised one.
    while run_one({"REFRESH_USER"}):
        pass
    personalised = api_client.get("/api/v1/recommendations", headers=headers).json()
    assert personalised["strategy"] == "FOLD_IN"

    profile = api_client.get("/api/v1/users/me/profile", headers=headers).json()
    assert {g["status"] for g in profile["genres"]} <= {"INTERESTED", "WEAK_INTEREST", "DISINTERESTED", "UNKNOWN"}
    session = api_client.get("/api/v1/sessions/current", headers=headers).json()
    assert len(session["events"]) == 5


def test_interaction_validation_and_idempotency(api_client, app_user, engine_ready):
    headers = app_user["headers"]
    bad = api_client.post("/api/v1/interactions", headers=headers,
                          json={"movie_id": STAR_WARS, "event_type": "RATING", "rating": 4.3})
    assert bad.status_code == 422
    unknown = api_client.post("/api/v1/interactions", headers=headers,
                              json={"movie_id": 99_999_999, "event_type": "LIKE"})
    assert unknown.status_code == 422
    future = api_client.post("/api/v1/interactions", headers=headers, json={
        "movie_id": STAR_WARS, "event_type": "LIKE",
        "occurred_at": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()})
    assert future.status_code == 422
    payload = {"movie_id": STAR_WARS, "event_type": "LIKE", "idempotency_key": "retry-1"}
    first = api_client.post("/api/v1/interactions", headers=headers, json=payload).json()
    second = api_client.post("/api/v1/interactions", headers=headers, json=payload).json()
    assert first["items"][0]["duplicate"] is False
    assert second["items"][0]["duplicate"] is True
    assert first["items"][0]["interaction_id"] == second["items"][0]["interaction_id"]


def test_session_expiry_and_late_events(app_user, engine_ready, db_session):
    user_id = app_user["user_id"]
    base = datetime.now(timezone.utc) - timedelta(hours=6)
    processor = InteractionProcessor(db_session)
    r1 = processor.record(user_id, [InteractionInput(STAR_WARS, "RATING", 5, base)])
    r2 = processor.record(user_id, [InteractionInput(EMPIRE, "RATING", 4, base + timedelta(minutes=30))])
    assert r1.session_id == r2.session_id  # within the 60-minute timeout
    r3 = processor.record(user_id, [InteractionInput(JEDI, "RATING", 4, base + timedelta(hours=3))])
    assert r3.session_id != r2.session_id  # gap > timeout -> new session
    late = processor.record(user_id, [InteractionInput(MATRIX, "RATING", 5, base - timedelta(hours=2))])
    assert late.outcomes[0].late is True and late.outcomes[0].attached is False
    statuses = db_session.execute(text("SELECT status FROM app.user_sessions WHERE user_id = :u ORDER BY session_id"),
                                  {"u": user_id}).scalars().all()
    assert statuses == ["EXPIRED", "ACTIVE"]


def test_variants_and_logging(app_user, engine_ready, db_session):
    service = RecommendationService(db_session)
    for variant in Variant:
        result = service.recommend(app_user["user_id"], variant=variant)
        assert result["variant"] == variant.value and len(result["items"]) == 10
        if variant == Variant.M1:
            assert {i["pool_type"] for i in result["items"]} == {"PREFERENCE"}
    logged = db_session.execute(text("SELECT COUNT(*) FROM app.recommendation_logs WHERE user_id = :u"),
                                {"u": app_user["user_id"]}).scalar()
    assert logged == 4


def test_job_queue_deduplication(db_session):
    jobs = JobService(db_session)
    key = "pytest-dedup"
    try:
        first = jobs.enqueue("EXPIRE_SESSIONS", {}, dedup_key=key)
        second = jobs.enqueue("EXPIRE_SESSIONS", {}, dedup_key=key)
        db_session.commit()
        assert first == second
    finally:
        db_session.execute(text("DELETE FROM app.background_jobs WHERE dedup_key = :k"), {"k": key})
        db_session.commit()


def test_admin_endpoints_require_admin(api_client, app_user, admin_user, engine_ready):
    assert api_client.get("/api/v1/pipelines", headers=app_user["headers"]).status_code == 403
    assert api_client.get("/api/v1/simulations", headers=app_user["headers"]).status_code == 403
    active = api_client.get("/api/v1/pipelines/active", headers=admin_user["headers"])
    assert active.status_code == 200 and active.json()["is_active"] is True
    assert api_client.get("/api/v1/jobs", headers=admin_user["headers"]).status_code == 200


def test_movie_search_and_detail(api_client, engine_ready, db_session):
    found = api_client.get("/api/v1/movies", params={"q": "star wars", "sort": "popular"}).json()
    db_session.execute(text("DELETE FROM app.search_logs WHERE normalized_query = 'star wars' "
                            "AND searched_at > NOW() - INTERVAL '10 minutes'"))
    db_session.commit()
    assert found["total"] >= 4 and "Star Wars" in found["items"][0]["title"]
    detail = api_client.get(f"/api/v1/movies/{STAR_WARS}").json()
    assert detail["genres"] and detail["similar_cf"] and detail["similar_content"]
    assert detail["display_title"].startswith("Star Wars")
    assert detail["similar_cf"][0]["similarity"] >= detail["similar_cf"][-1]["similarity"]
    genres = api_client.get("/api/v1/genres").json()
    assert len(genres) == 18


@pytest.mark.parametrize("path", ["/api/v1/recommendations", "/api/v1/sessions/current", "/api/v1/users/me/profile"])
def test_personal_endpoints_require_jwt(api_client, path):
    assert api_client.get(path).status_code == 401
