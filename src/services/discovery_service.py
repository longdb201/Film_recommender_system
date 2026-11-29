"""Discovery: search, autocomplete, charts, themed collections, moods and cards."""

from __future__ import annotations

import threading
import time

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.services.catalog_index import (
    CHARTS,
    THEMES,
    MovieIndex,
    SearchFilters,
    movie_index_cache,
    normalize,
)
from src.services.engine_context import engine_cache
from src.services.library_service import LibraryService

MOODS = {
    "happy": {"label": "Vui vẻ, sảng khoái", "genres": {"Comedy", "Animation", "Musical", "Children's"},
              "description": "Những bộ phim giúp bạn cười thật tươi"},
    "touching": {"label": "Cảm động, sâu lắng", "genres": {"Drama", "Romance"},
                 "description": "Câu chuyện chạm đến cảm xúc"},
    "chill": {"label": "Nhẹ nhàng thư giãn", "genres": {"Comedy", "Romance", "Musical", "Documentary", "Animation"},
              "exclude": {"Horror", "War", "Thriller"}, "description": "Không cần suy nghĩ nhiều, chỉ cần thư giãn"},
    "thrill": {"label": "Hồi hộp gay cấn", "genres": {"Thriller", "Action", "Crime", "Horror"},
               "description": "Tim đập nhanh từ đầu đến cuối"},
    "mind": {"label": "Muốn động não", "genres": {"Mystery", "Sci-Fi", "Film-Noir"},
             "description": "Những cú twist và câu đố hóc búa"},
    "adventure": {"label": "Phiêu lưu khám phá", "genres": {"Adventure", "Fantasy", "Sci-Fi", "Western"},
                  "description": "Đi đến những vùng đất mới"},
    "romantic": {"label": "Hẹn hò lãng mạn", "genres": {"Romance"},
                 "description": "Cho buổi tối ngọt ngào"},
    "family": {"label": "Xem cùng gia đình", "genres": {"Children's", "Animation", "Comedy", "Adventure", "Fantasy"},
               "kids": True, "description": "Phù hợp cho mọi lứa tuổi"},
}


class TrendingCache:
    """Time-decayed interest; online activity of the last 14 days dominates."""

    TTL = 600.0

    def __init__(self):
        self._lock = threading.Lock()
        self._value: dict[int, float] = {}
        self._stamp = 0.0
        self._historical: dict[int, dict[int, float]] = {}

    def get(self, db: Session) -> dict[int, float]:
        with self._lock:
            if self._value and time.monotonic() - self._stamp < self.TTL:
                return self._value
            ctx = engine_cache.get(db, required=False)
            historical = {}
            if ctx is not None:
                historical = self._historical.get(ctx.dataset_id)
                if historical is None:
                    historical = self._compute_historical(db, ctx.dataset_id)
                    self._historical = {ctx.dataset_id: historical}
            online = {int(m): float(v) for m, v in db.execute(text(
                """
                SELECT movie_id, SUM(EXP(-EXTRACT(EPOCH FROM (NOW() - created_at)) / (86400.0 * 3)))
                FROM core.interactions
                WHERE source <> 'MOVIELENS' AND created_at > NOW() - INTERVAL '14 days'
                  AND event_type IN ('RATING', 'VIEW', 'LIKE', 'CLICK')
                GROUP BY movie_id
                """)).all()}
            top_online = max(online.values(), default=0.0) or 1.0
            top_hist = max(historical.values(), default=0.0) or 1.0
            merged: dict[int, float] = {}
            for movie_id, value in historical.items():
                merged[int(movie_id)] = float(value) / top_hist
            for movie_id, value in online.items():
                merged[int(movie_id)] = merged.get(int(movie_id), 0.0) + 10.0 * float(value) / top_online
            self._value, self._stamp = merged, time.monotonic()
            return merged

    @staticmethod
    def _compute_historical(db: Session, dataset_id: int) -> dict[int, float]:
        rows = db.execute(text(
            """
            WITH visible AS (
                SELECT i.movie_id, i.occurred_at FROM ml.dataset_interactions di
                JOIN core.interactions i ON i.interaction_id = di.interaction_id
                WHERE di.dataset_id = :d AND di.split_type IN ('TRAIN', 'VALIDATION')
            ), latest AS (SELECT MAX(occurred_at) AS t FROM visible)
            SELECT v.movie_id, SUM(EXP(-EXTRACT(EPOCH FROM (l.t - v.occurred_at)) / (86400.0 * 60)))
            FROM visible v, latest l WHERE v.occurred_at > l.t - INTERVAL '365 days'
            GROUP BY v.movie_id
            """), {"d": dataset_id}).all()
        return {int(m): float(s) for m, s in rows}


trending_cache = TrendingCache()


class DiscoveryService:
    def __init__(self, db: Session):
        self.db = db
        self.index: MovieIndex = movie_index_cache.get(db)

    # ------------------------------------------------------------- cards
    def card(self, i: int, flags: dict | None = None, *, detail: bool = False) -> dict:
        idx = self.index
        year = idx.years[i]
        item = {
            "movie_id": int(idx.ids[i]),
            "title": idx.titles[i],
            "display_title": idx.display[i],
            "release_year": None if np.isnan(year) else int(year),
            "genres": idx.genre_names_of(i),
            "rating_mean": None if np.isnan(idx.rating_mean[i]) else round(float(idx.rating_mean[i]), 2),
            "rating_count": int(idx.rating_count[i]),
            "quality": None if np.isnan(idx.quality[i]) else round(float(idx.quality[i]), 3),
            "poster_url": idx.poster[i],
            "runtime_minutes": None if np.isnan(idx.runtime[i]) else int(idx.runtime[i]),
            "country": idx.country[i],
            "age_rating": idx.age_rating[i],
            "is_new": bool(idx.is_new[i]),
            "kid_safe": bool(idx.kid_safe[i]),
            "is_hidden": bool(idx.hidden[i]),
        }
        if detail:
            item.update({"overview": idx.overview[i], "trailer_url": idx.trailer[i],
                         "directors": idx.directors[i], "cast": idx.cast[i]})
        if flags is not None:
            item.update(flags.get(item["movie_id"], {"in_watchlist": False, "in_favorites": False, "my_rating": None}))
        return item

    def cards(self, positions: list[int], user_id: int | None = None) -> list[dict]:
        flags = LibraryService(self.db).flags(user_id, [int(self.index.ids[i]) for i in positions]) if user_id else None
        return [self.card(i, flags) for i in positions]

    def cards_for_ids(self, movie_ids: list[int], user_id: int | None = None) -> list[dict]:
        positions = [self.index.pos[int(m)] for m in movie_ids if int(m) in self.index.pos]
        return self.cards(positions, user_id)

    # ------------------------------------------------------------ search
    def search(self, query, filters: SearchFilters, sort: str, offset: int, limit: int,
               user_id: int | None, log: bool = True) -> dict:
        result = self.index.search(query, filters, sort, offset, limit)
        if log and query and normalize(query) and offset == 0:
            self.db.execute(text(
                "INSERT INTO app.search_logs (user_id, query, normalized_query, filters, result_count, corrected_query) "
                "VALUES (:u, :q, :n, CAST(:f AS jsonb), :c, :cq)"),
                {"u": user_id, "q": query[:200], "n": normalize(query)[:200], "f": _filters_json(filters),
                 "c": result.total, "cq": result.corrected_query})
            self.db.commit()
        return {
            "items": self.cards(result.positions, user_id),
            "total": result.total,
            "offset": offset,
            "limit": limit,
            "corrected_query": result.corrected_query,
            "did_you_mean": [{"movie_id": int(self.index.ids[i]), "display_title": self.index.display[i]}
                             for i in result.did_you_mean],
        }

    def suggest(self, query: str, kids: bool) -> list[dict]:
        positions = self.index.suggest(query, SearchFilters(kids_only=kids), limit=8)
        return [{k: v for k, v in self.card(i).items()
                 if k in ("movie_id", "display_title", "release_year", "genres", "poster_url", "rating_mean")}
                for i in positions]

    # ------------------------------------------------------ charts/themes
    def chart(self, key: str, *, kids: bool, limit: int, user_id: int | None) -> dict:
        if key not in CHARTS:
            raise KeyError(key)
        trending = trending_cache.get(self.db) if key == "trending" else None
        positions = self.index.chart(key, SearchFilters(kids_only=kids), limit, trending)
        return {"key": key, "title": CHARTS[key], "items": self.cards(positions, user_id)}

    def themes(self, *, kids: bool, preview: int = 12, user_id: int | None = None) -> list[dict]:
        out = []
        for theme in THEMES:
            positions = self.index.theme(theme, SearchFilters(kids_only=kids), preview)
            if positions:
                out.append({"key": theme.key, "name": theme.name, "description": theme.description,
                            "items": self.cards(positions, user_id)})
        return out

    def theme(self, key: str, *, kids: bool, limit: int, user_id: int | None) -> dict:
        theme = next((t for t in THEMES if t.key == key), None)
        if theme is None:
            raise KeyError(key)
        positions = self.index.theme(theme, SearchFilters(kids_only=kids), limit)
        return {"key": theme.key, "name": theme.name, "description": theme.description,
                "items": self.cards(positions, user_id)}

    def mood_allowed(self, mood: str, kids: bool) -> set[int]:
        spec = MOODS[mood]
        mask = self.index.genre_mask(spec["genres"]) & ~self.index.hidden
        if spec.get("exclude"):
            mask &= ~self.index.genre_mask(spec["exclude"])
        if kids or spec.get("kids"):
            mask &= self.index.kid_safe
        return {int(m) for m in self.index.ids[mask]}

    def top_quality_ids(self, allowed: set[int], limit: int, min_votes: int = 50) -> list[int]:
        idx = self.index
        mask = np.isin(idx.ids, list(allowed)) & (idx.rating_count >= min_votes)
        cand = np.flatnonzero(mask)
        order = cand[np.argsort(-np.nan_to_num(idx.quality[cand], nan=0), kind="stable")]
        return [int(idx.ids[i]) for i in order[:limit]]

    def excluded_for_viewer(self, kids: bool) -> set[int]:
        idx = self.index
        mask = idx.hidden | (~idx.kid_safe if kids else np.zeros(len(idx.ids), dtype=bool))
        return {int(m) for m in idx.ids[mask]}


def _filters_json(filters: SearchFilters) -> str:
    import json

    data = {k: v for k, v in filters.__dict__.items() if v not in (None, [], set(), False, "any")}
    data.pop("exclude_ids", None)
    return json.dumps(data, default=list)
