"""Integration tests: personal statistics tab, session parameters and the parameter-study API."""

import pytest

STAR_WARS, EMPIRE, MATRIX = 260, 1196, 2571


def test_personal_statistics_and_session_parameters(api_client, app_user, engine_ready):
    headers = app_user["headers"]
    assert api_client.get("/api/v1/users/me/stats").status_code == 401
    first = api_client.get("/api/v1/recommendations", headers=headers)
    assert first.status_code == 200, first.text
    response = api_client.post("/api/v1/interactions/batch", headers=headers, json={"items": [
        {"movie_id": STAR_WARS, "event_type": "RATING", "rating": 5},
        {"movie_id": EMPIRE, "event_type": "RATING", "rating": 4},
        {"movie_id": MATRIX, "event_type": "RATING", "rating": 2},
    ]})
    assert response.status_code == 201, response.text

    stats = api_client.get("/api/v1/users/me/stats", headers=headers, params={"days": 7})
    assert stats.status_code == 200, stats.text
    body = stats.json()
    assert body["totals"]["by_event"]["RATING"] == 3
    assert body["totals"]["rated_movies"] == 3
    assert body["totals"]["mean_rating"] == pytest.approx(11 / 3, abs=0.01)
    assert len(body["daily"]) == 7 and sum(d["ratings"] for d in body["daily"]) == 3
    assert {r["rating"] for r in body["ratings"]} == {5.0, 4.0, 2.0}
    assert body["genres"] and body["genres"][0]["movies"] >= 1
    assert body["sessions"]["sessions"] >= 1 and body["sessions"]["interactions"] == 3
    assert body["recommendations"]["requests"] >= 1
    assert {e["pool_type"] for e in body["recommendations"]["engagement"]} >= {"PREFERENCE"}
    assert set(body["library"]) == {"watchlist", "favorites", "collections", "reviews"}
    assert [m["rating"] for m in body["top_rated"]][:1] == [5.0]

    session = api_client.get("/api/v1/sessions/current", headers=headers).json()
    p = session["parameters"]
    assert session["interaction_count"] == 3
    expected_alpha = max(1 / (1 + p["rho"] * 3), p["alpha_floor"])
    assert session["weights"]["alpha"] == pytest.approx(expected_alpha, abs=1e-4)
    assert session["weights"]["alpha"] + session["weights"]["beta"] == pytest.approx(1.0)
    assert session["refresh"]["min_positive"] >= 1 and session["refresh"]["max_change"] >= 0
    assert session["generation"]["strategy"] in {"COLD_START", "FOLD_IN", "CF"}
    assert session["long_term"]["ratings"] == 3
    assert sum(session["exploration_groups"].values()) == session["exploration_pool_size"]


def test_parameter_study_endpoints_are_admin_only(api_client, app_user, admin_user):
    assert api_client.get("/api/v1/models/experiments", headers=app_user["headers"]).status_code == 403
    listed = api_client.get("/api/v1/models/experiments", headers=admin_user["headers"])
    assert listed.status_code == 200
    latest = api_client.get("/api/v1/models/experiments/latest", headers=admin_user["headers"])
    assert latest.status_code in (200, 404)
    if latest.status_code == 200:
        report = latest.json()
        assert {"protocol", "sweeps", "analyses", "current_config", "recommended_overrides"} <= set(report)
        assert report["study_id"] == listed.json()[0]["study_id"]
    assert api_client.get("/api/v1/models/experiments/abc", headers=admin_user["headers"]).status_code == 422
    assert api_client.get("/api/v1/models/experiments/999999999", headers=admin_user["headers"]).status_code == 404
