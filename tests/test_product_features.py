"""Integration tests of the product features (search, lists, reviews, profiles, admin)."""

from sqlalchemy import text

from src.workers.background import run_one

MATRIX, TOY_STORY, SCREAM = 2571, 1, 1717
API = "/api/v1"


def _drop_search_logs(db, queries) -> None:
    """Searches made by tests must not pollute the admin statistics."""
    db.execute(text("DELETE FROM app.search_logs WHERE normalized_query = ANY(:q) "
                    "AND searched_at > NOW() - INTERVAL '10 minutes'"), {"q": list(queries)})
    db.commit()


def _genres(client) -> dict[str, int]:
    return {g["name"]: g["genre_id"] for g in client.get(f"{API}/genres").json()}


# ------------------------------------------------------------------ search
def test_search_normalisation_correction_filters_and_autocomplete(api_client, engine_ready, db_session):
    found = api_client.get(f"{API}/movies", params={"q": "the matrix"}).json()
    assert found["items"][0]["movie_id"] == MATRIX and found["items"][0]["display_title"] == "The Matrix"

    typo = api_client.get(f"{API}/movies", params={"q": "terminatr"}).json()
    assert typo["corrected_query"] == "terminator"
    assert any("Terminator" in m["display_title"] for m in typo["items"])

    suggest = api_client.get(f"{API}/movies/suggest", params={"q": "toy st"}).json()
    assert suggest["items"][0]["movie_id"] == TOY_STORY

    genres = _genres(api_client)
    params = {"genre_ids": f"{genres['Animation']},{genres['Comedy']}", "genre_mode": "all",
              "year_from": 1990, "year_to": 1999, "min_votes": 100, "sort": "quality"}
    filtered = api_client.get(f"{API}/movies", params=params).json()
    assert filtered["total"] > 0
    for movie in filtered["items"]:
        assert {"Animation", "Comedy"} <= set(movie["genres"])
        assert 1990 <= movie["release_year"] <= 1999 and movie["rating_count"] >= 100
    logged = db_session.execute(text(
        "SELECT corrected_query FROM app.search_logs WHERE normalized_query = 'terminatr' "
        "ORDER BY search_id DESC LIMIT 1")).scalar()
    assert logged == "terminator"
    _drop_search_logs(db_session, ["the matrix", "terminatr", "toy st"])


def test_charts_and_collections(api_client, engine_ready):
    top = api_client.get(f"{API}/charts/top_rated", params={"limit": 10}).json()
    assert len(top["items"]) == 10
    assert all(m["rating_count"] >= 100 for m in top["items"])
    trending = api_client.get(f"{API}/charts/trending", params={"limit": 5}).json()
    assert trending["items"]
    collections = api_client.get(f"{API}/collections").json()
    keys = {t["key"] for t in collections["themes"]}
    assert {"mind-benders", "family-animation"} <= keys
    family = api_client.get(f"{API}/collections/themes/family-animation").json()
    assert family["items"] and all(m["kid_safe"] for m in family["items"])
    assert api_client.get(f"{API}/charts/unknown").status_code == 404


# ----------------------------------------------------------- lists & reviews
def test_watchlist_favorites_and_collections(api_client, app_user, second_user, engine_ready, db_session):
    h = app_user["headers"]
    assert api_client.put(f"{API}/me/watchlist/{MATRIX}", headers=h).json()["added"] is True
    assert api_client.put(f"{API}/me/watchlist/{MATRIX}", headers=h).json()["added"] is False
    favorite = api_client.put(f"{API}/me/favorites/{TOY_STORY}", headers=h).json()
    assert favorite["recommender_signal"] is not None  # favourite -> LIKE event
    liked = db_session.execute(text("SELECT COUNT(*) FROM core.interactions WHERE user_id = :u AND movie_id = :m "
                                    "AND event_type = 'LIKE'"), {"u": app_user["user_id"], "m": TOY_STORY}).scalar()
    assert liked == 1

    card = api_client.get(f"{API}/movies", params={"q": "the matrix"}, headers=h).json()["items"][0]
    assert card["in_watchlist"] is True and card["in_favorites"] is False
    _drop_search_logs(db_session, ["the matrix"])
    watchlist = api_client.get(f"{API}/me/watchlist", headers=h).json()
    assert [m["movie_id"] for m in watchlist["items"]] == [MATRIX]

    created = api_client.post(f"{API}/collections", headers=h, json={"name": "Cuối tuần", "is_public": False}).json()
    cid = created["collection_id"]
    assert api_client.post(f"{API}/collections/{cid}/items", headers=h,
                           json={"movie_id": MATRIX, "note": "xem lại"}).status_code == 201
    view = api_client.get(f"{API}/collections/{cid}", headers=h).json()
    assert view["items"][0]["note"] == "xem lại" and view["is_mine"] is True
    # Private collections are invisible to other users until shared.
    assert api_client.get(f"{API}/collections/{cid}", headers=second_user["headers"]).status_code == 404
    api_client.patch(f"{API}/collections/{cid}", headers=h, json={"is_public": True})
    assert api_client.get(f"{API}/collections/{cid}", headers=second_user["headers"]).status_code == 200
    lists = api_client.get(f"{API}/me/lists", headers=h).json()
    assert [entry["kind"] for entry in lists][:2] == ["WATCHLIST", "FAVORITES"]
    assert api_client.delete(f"{API}/collections/{cid}", headers=h).json()["deleted"] == cid
    assert api_client.delete(f"{API}/me/watchlist/{MATRIX}", headers=h).json()["removed"] is True


def test_reviews_votes_reports_and_moderation(api_client, app_user, second_user, admin_user, engine_ready, db_session):
    author, reader = app_user["headers"], second_user["headers"]
    saved = api_client.put(f"{API}/movies/{MATRIX}/review", headers=author, json={
        "content": "Twist ở cuối phim rất bất ngờ", "rating": 5, "has_spoiler": True}).json()
    assert saved["recommender_signal"] is not None  # star rating -> RATING event
    listing = api_client.get(f"{API}/movies/{MATRIX}/reviews", headers=reader).json()
    review = next(r for r in listing["items"] if r["review_id"] == saved["review_id"])
    assert review["has_spoiler"] is True and review["is_mine"] is False
    assert api_client.post(f"{API}/reviews/{saved['review_id']}/helpful", headers=reader).json()["helpful_count"] == 1
    assert api_client.post(f"{API}/reviews/{saved['review_id']}/helpful", headers=author).status_code == 422
    assert api_client.post(f"{API}/reviews/{saved['review_id']}/report", headers=reader,
                           json={"reason": "Tiết lộ nội dung"}).json()["report_count"] == 1

    reported = api_client.get(f"{API}/admin/reviews", headers=admin_user["headers"], params={"reported": True}).json()
    assert any(r["review_id"] == saved["review_id"] for r in reported["items"])
    api_client.patch(f"{API}/admin/reviews/{saved['review_id']}", headers=admin_user["headers"],
                     json={"status": "HIDDEN", "note": "Spam"})
    hidden_for_reader = api_client.get(f"{API}/movies/{MATRIX}/reviews", headers=reader).json()
    assert all(r["review_id"] != saved["review_id"] for r in hidden_for_reader["items"])
    notes = api_client.get(f"{API}/notifications", headers=author).json()
    assert {"WELCOME", "REVIEW_MODERATED"} <= {n["kind"] for n in notes["items"]}
    assert api_client.post(f"{API}/notifications/read", headers=author, json={}).json()["updated"] >= 2
    assert api_client.get(f"{API}/notifications/unread-count", headers=author).json()["unread"] == 0


# ---------------------------------------------------------------- profiles
def test_kids_profile_filters_content(api_client, app_user, engine_ready, db_session):
    h = app_user["headers"]
    kid = api_client.post(f"{API}/auth/profiles", headers=h, json={"name": "Bé Na", "is_kids": True}).json()
    assert len(api_client.get(f"{API}/auth/profiles", headers=h).json()) == 2
    token = api_client.post(f"{API}/auth/profiles/{kid['profile_id']}/switch", headers=h).json()["access_token"]
    kh = {"Authorization": f"Bearer {token}"}
    me = api_client.get(f"{API}/auth/me", headers=kh).json()
    assert me["profile"]["is_kids"] is True and me["email"] == app_user["email"]

    recs = api_client.get(f"{API}/recommendations", headers=kh).json()
    assert recs["items"] and all(item["movie"]["kid_safe"] for item in recs["items"])
    search = api_client.get(f"{API}/movies", params={"q": "scream"}, headers=kh).json()
    assert SCREAM not in {m["movie_id"] for m in search["items"]}
    _drop_search_logs(db_session, ["scream"])
    assert api_client.get(f"{API}/movies/{SCREAM}", headers=kh).status_code == 403
    # The kids profile has its own user id: separate taste, sessions and lists.
    assert recs["user_id"] == kid["user_id"] != app_user["user_id"]
    assert api_client.delete(f"{API}/auth/profiles/{kid['profile_id']}", headers=h).json()["deleted"] == kid["profile_id"]


# ------------------------------------------------- context recommendations
def test_mood_surprise_and_because(api_client, app_user, engine_ready):
    h = app_user["headers"]
    moods = {m["key"] for m in api_client.get(f"{API}/recommendations/moods").json()}
    assert {"happy", "family", "mind"} <= moods
    happy = api_client.get(f"{API}/recommendations/mood/happy", headers=h).json()
    assert happy["mood"]["key"] == "happy" and happy["items"]
    mood_genres = {"Comedy", "Animation", "Musical", "Children's"}
    assert all(set(item["movie"]["genres"]) & mood_genres for item in happy["items"])
    surprise = api_client.get(f"{API}/recommendations/surprise").json()  # anonymous works too
    assert surprise["movie"]["rating_count"] >= 100
    api_client.post(f"{API}/interactions/batch", headers=h, json={"items": [
        {"movie_id": m, "event_type": "RATING", "rating": 5} for m in (MATRIX, 260, 1196)]})
    rows = api_client.get(f"{API}/recommendations/because", headers=h).json()
    assert rows and rows[0]["seed"]["movie_id"] in {MATRIX, 260, 1196} and len(rows[0]["items"]) >= 4


# ------------------------------------------------------------------- admin
def test_admin_stats_accounts_and_cms(api_client, app_user, admin_user, engine_ready, db_session):
    ah = admin_user["headers"]
    stats = api_client.get(f"{API}/admin/stats", headers=ah, params={"days": 7}).json()
    assert len(stats["daily"]) == 7 and stats["totals"]["movies"] > 3800 and "retention" in stats
    assert api_client.get(f"{API}/admin/stats", headers=app_user["headers"]).status_code == 403

    accounts = api_client.get(f"{API}/admin/accounts", headers=ah, params={"q": app_user["email"]}).json()
    account_id = accounts["items"][0]["account_id"]
    api_client.patch(f"{API}/admin/accounts/{account_id}", headers=ah, json={"is_active": False})
    login = api_client.post(f"{API}/auth/login", json={"email": app_user["email"], "password": "Password123"})
    assert login.status_code == 401  # locked accounts cannot log in
    api_client.patch(f"{API}/admin/accounts/{account_id}", headers=ah, json={"is_active": True})
    own = api_client.get(f"{API}/admin/accounts", headers=ah, params={"q": admin_user["email"]}).json()
    assert api_client.patch(f"{API}/admin/accounts/{own['items'][0]['account_id']}", headers=ah,
                            json={"is_active": False}).status_code == 409

    genres = _genres(api_client)
    api_client.put(f"{API}/users/me/genre-preferences", headers=app_user["headers"],
                   json={"genre_ids": [genres["Documentary"]]})
    created = api_client.post(f"{API}/movies", headers=ah, json={
        "title": "Pytest Documentary", "release_year": 2024, "genre_ids": [genres["Documentary"]],
        "overview": "Phim tài liệu thử nghiệm về hệ thống gợi ý", "directors": ["Nguyễn Văn A"],
        "poster_url": "https://example.com/poster.jpg", "runtime_minutes": 95, "country": "Việt Nam"}).json()
    movie_id = created["movie_id"]
    try:
        assert created["directors"] == ["Nguyễn Văn A"] and created["runtime_minutes"] == 95
        by_director = api_client.get(f"{API}/movies", params={"q": "nguyen van"}).json()
        assert movie_id in {m["movie_id"] for m in by_director["items"]}
        while run_one({"REFRESH_MOVIE"}):  # content similarities + notifications
            pass
        notes = api_client.get(f"{API}/notifications", headers=app_user["headers"]).json()["items"]
        assert any(n["kind"] == "NEW_MOVIE" and n["movie_id"] == movie_id for n in notes)
        api_client.patch(f"{API}/movies/{movie_id}", headers=ah, json={"is_hidden": True})
        assert movie_id not in {m["movie_id"] for m in
                                api_client.get(f"{API}/movies", params={"q": "pytest documentary"}).json()["items"]}
        assert api_client.get(f"{API}/movies/{movie_id}").status_code == 404
        assert api_client.delete(f"{API}/movies/{MATRIX}", headers=ah).status_code == 409  # has interactions
        assert api_client.delete(f"{API}/movies/{movie_id}", headers=ah).json()["deleted"] == movie_id
    finally:
        db_session.rollback()
        _drop_search_logs(db_session, ["nguyen van", "pytest documentary"])
        # The NEW_MOVIE job may have notified real account holders too: remove those notices.
        db_session.execute(text("DELETE FROM app.notifications WHERE movie_id = :m"), {"m": movie_id})
        db_session.execute(text("DELETE FROM app.background_jobs WHERE dedup_key = :k"),
                           {"k": f"new-movie:{movie_id}"})
        db_session.execute(text("DELETE FROM core.movies WHERE movie_id = :m"), {"m": movie_id})
        db_session.commit()
