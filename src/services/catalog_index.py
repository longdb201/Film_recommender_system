"""In-memory movie index for search, autocomplete, filters, charts and themes.

MovieLens titles look like "Matrix, The" or "City of Lost Children, The
(Cité des enfants perdus, La)"; the index derives normalised search forms
("the matrix", "cite des enfants perdus") and a display title ("The Matrix").
"""

from __future__ import annotations

import difflib
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.services.engine_context import engine_cache

ARTICLES = {"the", "a", "an", "les", "la", "le", "l'", "il", "das", "der", "die", "el", "los", "las", "lo", "i"}
KIDS_GENRES = {"Children's", "Animation"}
BLOCKED_FOR_KIDS = {"Horror", "Thriller", "Crime", "War", "Film-Noir"}
KIDS_AGE_RATINGS = {"P", "K", "G", "TV-Y", "TV-G", "PG"}
STOPWORDS = ARTICLES | {"of", "and", "in", "on", "to", "for", "de", "des", "du", "et", "with", "part"}
_ARTICLE_SUFFIX = re.compile(r"^(?P<body>.+?),\s*(?P<article>the|a|an|les|la|le|l'|il|das|der|die|el|los|las|lo|i)$",
                             re.IGNORECASE)
_PAREN = re.compile(r"\(([^()]*)\)")


def strip_accents(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", value) if not unicodedata.combining(c))


def normalize(value: str) -> str:
    value = strip_accents(value or "").lower().replace("&", " and ")
    value = re.sub(r"[^a-z0-9']+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def reorder_article(part: str) -> str:
    match = _ARTICLE_SUFFIX.match(part.strip())
    if not match:
        return part.strip()
    article = match.group("article")
    joiner = "" if article.endswith("'") else " "
    return f"{article.capitalize()}{joiner}{match.group('body').strip()}"


def display_title(title: str) -> str:
    """'Matrix, The' -> 'The Matrix' (aliases in parentheses are kept)."""
    main = _PAREN.sub("", title).strip()
    aliases = _PAREN.findall(title)
    shown = reorder_article(main)
    if aliases:
        shown += " (" + "; ".join(reorder_article(a.replace("a.k.a.", "").strip()) for a in aliases) + ")"
    return shown


def title_forms(title: str) -> list[str]:
    parts = [_PAREN.sub("", title)] + [a.replace("a.k.a.", "") for a in _PAREN.findall(title)]
    forms: list[str] = []
    for part in parts:
        for variant in (reorder_article(part), part):
            norm = normalize(variant)
            if norm and norm not in forms:
                forms.append(norm)
    return forms


def trigrams(value: str) -> set[str]:
    padded = f"  {value} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


@dataclass(frozen=True)
class Theme:
    key: str
    name: str
    description: str
    genres_any: frozenset = frozenset()
    genres_none: frozenset = frozenset()
    year_min: int | None = None
    year_max: int | None = None
    min_count: int = 50
    max_count: int | None = None
    min_mean: float | None = None
    kid_safe: bool = False


THEMES = [
    Theme("mind-benders", "Hack não & bí ẩn", "Những câu chuyện khiến bạn suy nghĩ đến phút cuối",
          frozenset({"Mystery", "Sci-Fi", "Film-Noir"})),
    Theme("family-animation", "Hoạt hình cho cả nhà", "Phim hoạt hình và thiếu nhi được yêu thích",
          frozenset({"Animation", "Children's"}), kid_safe=True),
    Theme("laugh-out-loud", "Cười thả ga", "Phim hài được khán giả chấm điểm cao",
          frozenset({"Comedy"}), frozenset({"Horror", "War"})),
    Theme("romance", "Chuyện tình lãng mạn", "Những chuyện tình đáng nhớ trên màn ảnh", frozenset({"Romance"})),
    Theme("adrenaline", "Hành động bùng nổ", "Hành động, phiêu lưu, nghẹt thở", frozenset({"Action", "Adventure"})),
    Theme("horror-night", "Đêm kinh dị", "Dành cho người yêu cảm giác sợ hãi", frozenset({"Horror"}), min_count=30),
    Theme("war-stories", "Ký ức chiến tranh", "Phim chiến tranh kinh điển", frozenset({"War"})),
    Theme("timeless-classics", "Kinh điển vượt thời gian", "Tác phẩm trước năm 1970 vẫn được yêu thích",
          year_max=1969, min_count=100),
    Theme("nineties", "Thanh xuân thập niên 90", "Những bộ phim định hình thập niên 1990",
          year_min=1990, year_max=1999, min_count=200),
    Theme("hidden-gems", "Viên ngọc ẩn", "Điểm rất cao nhưng ít người biết đến",
          min_count=30, max_count=300, min_mean=4.0),
    Theme("documentaries", "Phim tài liệu đáng xem", "Câu chuyện có thật được kể hấp dẫn",
          frozenset({"Documentary"}), min_count=20),
    Theme("wild-west", "Miền Tây hoang dã", "Cao bồi, súng và những vùng đất hoang vu",
          frozenset({"Western"}), min_count=30),
]
THEME_BY_KEY = {t.key: t for t in THEMES}

CHARTS = {
    "trending": "Thịnh hành",
    "top_rated": "Đánh giá cao nhất",
    "popular": "Phổ biến nhất",
    "new_releases": "Phát hành gần đây",
    "recently_added": "Mới cập nhật",
    "hidden_gems": "Viên ngọc ẩn",
}


@dataclass
class SearchFilters:
    genre_ids: list[int] = field(default_factory=list)
    genre_mode: str = "any"          # any | all
    year_from: int | None = None
    year_to: int | None = None
    min_rating: float | None = None  # mean rating of the snapshot
    min_votes: int | None = None
    country: str | None = None
    max_runtime: int | None = None
    exclude_ids: set[int] = field(default_factory=set)
    kids_only: bool = False
    include_hidden: bool = False


@dataclass
class SearchResult:
    positions: list[int]
    total: int
    scores: dict[int, float]
    corrected_query: str | None = None
    did_you_mean: list[int] = field(default_factory=list)


class MovieIndex:
    def __init__(self, db: Session):
        ctx = engine_cache.get(db, required=False)
        rows = db.execute(text(
            """
            SELECT m.movie_id, m.title, m.release_year, m.overview, m.poster_url, m.trailer_url,
                   m.directors, m.cast_members, m.runtime_minutes, m.country, m.age_rating,
                   m.is_hidden, m.created_at,
                   COALESCE(array_agg(mg.genre_id) FILTER (WHERE mg.genre_id IS NOT NULL), '{}') AS genre_ids
            FROM core.movies m LEFT JOIN core.movie_genres mg ON mg.movie_id = m.movie_id
            GROUP BY m.movie_id ORDER BY m.movie_id
            """
        )).all()
        genres = db.execute(text("SELECT genre_id, name FROM core.genres ORDER BY genre_id")).all()
        self.genre_ids = [int(g[0]) for g in genres]
        self.genre_names = [g[1] for g in genres]
        self.genre_pos = {gid: i for i, gid in enumerate(self.genre_ids)}
        n = len(rows)
        self.ids = np.array([r[0] for r in rows], dtype=np.int64)
        self.pos = {int(m): i for i, m in enumerate(self.ids)}
        self.titles = [r[1] for r in rows]
        self.display = [display_title(r[1]) for r in rows]
        self.years = np.array([np.nan if r[2] is None else float(r[2]) for r in rows])
        self.overview = [r[3] for r in rows]
        self.poster = [r[4] for r in rows]
        self.trailer = [r[5] for r in rows]
        self.directors = [list(r[6] or []) for r in rows]
        self.cast = [list(r[7] or []) for r in rows]
        self.runtime = np.array([np.nan if r[8] is None else float(r[8]) for r in rows])
        self.country = [r[9] for r in rows]
        self.age_rating = [r[10] for r in rows]
        self.hidden = np.array([bool(r[11]) for r in rows])
        self.created_at = [r[12] for r in rows]
        self.genres = np.zeros((n, len(self.genre_ids)), dtype=bool)
        for i, r in enumerate(rows):
            for gid in r[13]:
                if gid in self.genre_pos:
                    self.genres[i, self.genre_pos[gid]] = True

        # Statistics of the active snapshot (or raw aggregates without one).
        self.rating_count = np.zeros(n, dtype=np.int64)
        self.rating_mean = np.full(n, np.nan)
        self.quality = np.full(n, np.nan)
        self.is_new = np.zeros(n, dtype=bool)
        if ctx is not None:
            cat = ctx.catalog
            cpos = np.array([cat.movie_index.get(int(m), -1) for m in self.ids])
            ok = cpos >= 0
            self.rating_count[ok] = cat.rating_count[cpos[ok]]
            self.rating_mean[ok] = cat.rating_mean[cpos[ok]]
            self.quality[ok] = cat.quality[cpos[ok]]
            self.is_new[ok] = cat.is_new[cpos[ok]]
            self.quality[~ok] = cat.global_mean
        else:
            for movie_id, count, mean in db.execute(text(
                "SELECT movie_id, COUNT(*), AVG(rating::float8) FROM core.interactions "
                "WHERE event_type = 'RATING' GROUP BY movie_id")).all():
                i = self.pos.get(int(movie_id))
                if i is not None:
                    self.rating_count[i] = count
                    self.rating_mean[i] = mean
            c = float(np.nanmean(self.rating_mean)) if np.isfinite(self.rating_mean).any() else 3.5
            self.quality = (self.rating_count * np.nan_to_num(self.rating_mean, nan=c) + 50 * c) / (self.rating_count + 50)
        self.popularity = np.log1p(self.rating_count)

        names = np.array(self.genre_names)
        kids_cols = np.isin(names, list(KIDS_GENRES))
        blocked_cols = np.isin(names, list(BLOCKED_FOR_KIDS))
        by_genre = self.genres[:, kids_cols].any(axis=1) & ~self.genres[:, blocked_cols].any(axis=1)
        self.kid_safe = np.array([
            (rating.upper() in KIDS_AGE_RATINGS) if rating else bool(safe)
            for rating, safe in zip(self.age_rating, by_genre)
        ])

        # Text search structures.
        self.forms = [title_forms(t) for t in self.titles]
        self.people = [normalize(" ".join(d + c)) for d, c in zip(self.directors, self.cast)]
        self.overview_norm = [normalize(o) if o else "" for o in self.overview]
        self.form_words = [set(" ".join(f).split()) for f in self.forms]
        self.vocabulary = sorted({w for words in self.form_words for w in words if len(w) > 2}
                                 | {w for p in self.people for w in p.split() if len(w) > 2})
        self.trigrams = [trigrams(f[0]) if f else set() for f in self.forms]

    # ------------------------------------------------------------ helpers
    def genre_mask(self, names: set[str]) -> np.ndarray:
        cols = [self.genre_pos[g] for g, name in zip(self.genre_ids, self.genre_names) if name in names]
        return self.genres[:, cols].any(axis=1) if cols else np.zeros(len(self.ids), dtype=bool)

    def genre_names_of(self, i: int) -> list[str]:
        return [self.genre_names[g] for g in np.flatnonzero(self.genres[i])]

    def base_mask(self, filters: SearchFilters) -> np.ndarray:
        mask = np.ones(len(self.ids), dtype=bool) if filters.include_hidden else ~self.hidden
        if filters.kids_only:
            mask &= self.kid_safe
        cols = [self.genre_pos[g] for g in filters.genre_ids if g in self.genre_pos]
        if cols:
            sub = self.genres[:, cols]
            mask &= sub.all(axis=1) if filters.genre_mode == "all" else sub.any(axis=1)
        if filters.year_from is not None:
            mask &= np.nan_to_num(self.years, nan=-1) >= filters.year_from
        if filters.year_to is not None:
            mask &= np.nan_to_num(self.years, nan=1e9) <= filters.year_to
        if filters.min_rating is not None:
            mask &= np.nan_to_num(self.rating_mean, nan=0) >= filters.min_rating
        if filters.min_votes is not None:
            mask &= self.rating_count >= filters.min_votes
        if filters.country:
            wanted = normalize(filters.country)
            mask &= np.array([bool(c) and normalize(c) == wanted for c in self.country])
        if filters.max_runtime is not None:
            mask &= np.nan_to_num(self.runtime, nan=1e9) <= filters.max_runtime
        if filters.exclude_ids:
            mask &= ~np.isin(self.ids, list(filters.exclude_ids))
        return mask

    # --------------------------------------------------------------- text
    def text_scores(self, query: str) -> np.ndarray:
        q = normalize(query)
        tokens = q.split()
        scores = np.zeros(len(self.ids))
        if not tokens:
            return scores
        for i, forms in enumerate(self.forms):
            best = 0.0
            for f in forms:
                if f == q:
                    best = 100.0
                    break
                if f.startswith(q):
                    best = max(best, 90.0)
                elif all(any(w.startswith(t) for w in f.split()) for t in tokens):
                    best = max(best, 75.0)
                elif q in f:
                    best = max(best, 65.0)
            if best == 0 and self.people[i] and all(
                    any(w.startswith(t) for w in self.people[i].split()) for t in tokens):
                best = 50.0
            if best == 0 and len(q) >= 4 and self.overview_norm[i] and all(
                    t in self.overview_norm[i].split() for t in tokens):
                best = 30.0
            significant = [t for t in tokens if len(t) > 2 and t not in STOPWORDS]
            if best == 0 and len(significant) >= 2:
                hit = sum(1 for t in significant if any(w.startswith(t) for w in self.form_words[i]))
                if hit / len(significant) >= 0.5:
                    best = 20.0 * hit / len(significant)
            scores[i] = best
        return scores

    def correct(self, query: str) -> str | None:
        """Token-level spelling correction against titles and people names."""
        tokens = normalize(query).split()
        vocab = set(self.vocabulary)
        changed = False
        out = []
        for t in tokens:
            # A token that is a prefix of a known word is still being typed: keep it.
            if len(t) >= 3 and t not in vocab and not any(v.startswith(t) for v in self.vocabulary):
                match = difflib.get_close_matches(t, self.vocabulary, n=1, cutoff=0.8)
                if match and match[0] != t:
                    out.append(match[0])
                    changed = True
                    continue
            out.append(t)
        return " ".join(out) if changed else None

    def did_you_mean(self, query: str, mask: np.ndarray, limit: int = 5) -> list[int]:
        grams = trigrams(normalize(query))
        if not grams:
            return []
        sims = np.array([2 * len(grams & g) / (len(grams) + len(g)) if g else 0.0 for g in self.trigrams])
        sims[~mask] = 0
        order = np.argsort(-(sims + 1e-4 * self.popularity))[:limit]
        return [int(i) for i in order if sims[i] >= 0.35]

    # ------------------------------------------------------------- search
    def search(self, query: str | None, filters: SearchFilters, sort: str, offset: int, limit: int) -> SearchResult:
        mask = self.base_mask(filters)
        scores = np.zeros(len(self.ids))
        corrected = None
        suggestions: list[int] = []
        if query and normalize(query):
            scores = self.text_scores(query)
            best = float(scores[mask].max()) if mask.any() else 0.0
            if best < 65:  # no strong match: try a spelling correction
                fixed = self.correct(query)
                if fixed:
                    alt = self.text_scores(fixed)
                    if mask.any() and float(alt[mask].max()) > best:
                        scores, corrected, best = alt, fixed, float(alt[mask].max())
            if best < 75 and (scores[mask] > 0).sum() < 3:
                suggestions = [i for i in self.did_you_mean(corrected or query, mask) if scores[i] == 0]
            mask = mask & (scores > 0)
        order = self.sort_positions(np.flatnonzero(mask), sort if sort != "relevance" or query else "popular",
                                    scores)
        page = [int(i) for i in order[offset:offset + limit]]
        return SearchResult(page, int(mask.sum()), {i: float(scores[i]) for i in page}, corrected, suggestions)

    def suggest(self, query: str, filters: SearchFilters, limit: int = 8) -> list[int]:
        if not normalize(query):
            return []
        scores = self.text_scores(query)
        mask = self.base_mask(filters) & (scores > 0)
        cand = np.flatnonzero(mask)
        order = cand[np.lexsort((-self.popularity[cand], -scores[cand]))]
        return [int(i) for i in order[:limit]]

    def sort_positions(self, positions: np.ndarray, sort: str, scores: np.ndarray | None = None) -> np.ndarray:
        if positions.size == 0:
            return positions
        pop = self.popularity[positions]
        if sort == "relevance" and scores is not None:
            keys = (-pop, -scores[positions])
        elif sort == "quality":
            keys = (-pop, -np.nan_to_num(self.quality[positions], nan=0))
        elif sort == "rating":
            keys = (-pop, -np.nan_to_num(self.rating_mean[positions], nan=0))
        elif sort == "year":
            keys = (-pop, -np.nan_to_num(self.years[positions], nan=0))
        elif sort == "title":
            return positions[np.argsort([self.display[i].lower() for i in positions], kind="stable")]
        elif sort == "newest":
            keys = (-self.ids[positions],)
        else:  # popular
            keys = (-np.nan_to_num(self.quality[positions], nan=0), -pop)
        return positions[np.lexsort(keys)]

    # ------------------------------------------------------- charts/themes
    def chart(self, key: str, filters: SearchFilters, limit: int, trending: dict[int, float] | None = None) -> list[int]:
        mask = self.base_mask(filters)
        if key == "trending" and trending:
            score = np.array([trending.get(int(m), 0.0) for m in self.ids])
            cand = np.flatnonzero(mask & (score > 0))
            order = cand[np.lexsort((-self.quality[cand], -score[cand]))]
        elif key == "top_rated":
            cand = np.flatnonzero(mask & (self.rating_count >= 100))
            order = cand[np.argsort(-self.quality[cand], kind="stable")]
        elif key == "new_releases":
            cand = np.flatnonzero(mask & (self.rating_count >= 20))
            order = cand[np.lexsort((-self.quality[cand], -np.nan_to_num(self.years[cand], nan=0)))]
        elif key == "recently_added":
            cand = np.flatnonzero(mask)
            order = cand[np.argsort(-self.ids[cand], kind="stable")]
        elif key == "hidden_gems":
            return self.theme(THEME_BY_KEY["hidden-gems"], filters, limit)
        else:  # popular (and trending without data)
            cand = np.flatnonzero(mask)
            order = cand[np.argsort(-self.rating_count[cand], kind="stable")]
        return [int(i) for i in order[:limit]]

    def theme(self, theme: Theme, filters: SearchFilters, limit: int) -> list[int]:
        mask = self.base_mask(filters) & (self.rating_count >= theme.min_count)
        if theme.genres_any:
            mask &= self.genre_mask(set(theme.genres_any))
        if theme.genres_none:
            mask &= ~self.genre_mask(set(theme.genres_none))
        if theme.year_min is not None:
            mask &= np.nan_to_num(self.years, nan=-1) >= theme.year_min
        if theme.year_max is not None:
            mask &= np.nan_to_num(self.years, nan=1e9) <= theme.year_max
        if theme.max_count is not None:
            mask &= self.rating_count <= theme.max_count
        if theme.min_mean is not None:
            mask &= np.nan_to_num(self.rating_mean, nan=0) >= theme.min_mean
        if theme.kid_safe:
            mask &= self.kid_safe
        cand = np.flatnonzero(mask)
        order = cand[np.argsort(-self.quality[cand], kind="stable")]
        return [int(i) for i in order[:limit]]


class MovieIndexCache:
    CHECK_INTERVAL = 5.0

    def __init__(self):
        self._lock = threading.Lock()
        self._index: MovieIndex | None = None
        self._version: str | None = None
        self._checked = 0.0

    def invalidate(self) -> None:
        with self._lock:
            self._checked = 0.0
            self._version = None

    def get(self, db: Session) -> MovieIndex:
        with self._lock:
            now = time.monotonic()
            if self._index is not None and now - self._checked < self.CHECK_INTERVAL:
                return self._index
            ctx = engine_cache.get(db, required=False)
            stamp = db.execute(text(
                "SELECT COUNT(*), COALESCE(MAX(updated_at)::text, ''), "
                "(SELECT COUNT(*) FROM core.movie_genres) FROM core.movies")).one()
            version = f"{ctx.catalog.version if ctx else 'none'}|{stamp[0]}|{stamp[1]}|{stamp[2]}"
            if self._index is None or version != self._version:
                self._index = MovieIndex(db)
                self._version = version
            self._checked = now
            return self._index


movie_index_cache = MovieIndexCache()


def kid_safe_ids(index: MovieIndex) -> set[int]:
    return {int(m) for m in index.ids[index.kid_safe]}


def unsafe_for_kids_ids(index: MovieIndex) -> set[int]:
    return {int(m) for m in index.ids[~index.kid_safe]}


def hidden_ids(index: MovieIndex) -> set[int]:
    return {int(m) for m in index.ids[index.hidden]}

