"""Watchlist, favorites and personal / featured collections."""

from __future__ import annotations

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.models.movie import Movie
from src.models.product import Collection, CollectionItem

SYSTEM_LISTS = {"WATCHLIST": "Xem sau", "FAVORITES": "Yêu thích"}


class LibraryError(ValueError):
    pass


class LibraryService:
    def __init__(self, db: Session):
        self.db = db

    # ------------------------------------------------------------ lists
    def system_list(self, user_id: int, kind: str) -> Collection:
        if kind not in SYSTEM_LISTS:
            raise LibraryError("Danh sách không hợp lệ")
        found = self.db.scalar(select(Collection).where(Collection.owner_user_id == user_id, Collection.kind == kind))
        if found is None:
            found = Collection(owner_user_id=user_id, kind=kind, name=SYSTEM_LISTS[kind])
            self.db.add(found)
            self.db.flush()
        return found

    def add(self, collection: Collection, movie_id: int, note: str | None = None) -> bool:
        if self.db.get(Movie, movie_id) is None:
            raise LibraryError("Phim không tồn tại")
        if self.db.get(CollectionItem, (collection.collection_id, movie_id)) is not None:
            return False
        self.db.add(CollectionItem(collection_id=collection.collection_id, movie_id=movie_id, note=note))
        self.db.execute(text("UPDATE app.collections SET updated_at = NOW() WHERE collection_id = :c"),
                        {"c": collection.collection_id})
        self.db.flush()
        return True

    def remove(self, collection: Collection, movie_id: int) -> bool:
        item = self.db.get(CollectionItem, (collection.collection_id, movie_id))
        if item is None:
            return False
        self.db.delete(item)
        self.db.flush()
        return True

    def items(self, collection_id: int, offset: int = 0, limit: int = 200) -> list[tuple[int, object, str | None]]:
        return [tuple(r) for r in self.db.execute(text(
            "SELECT movie_id, added_at, note FROM app.collection_items WHERE collection_id = :c "
            "ORDER BY added_at DESC OFFSET :o LIMIT :l"), {"c": collection_id, "o": offset, "l": limit}).all()]

    def overview(self, user_id: int) -> list[dict]:
        for kind in SYSTEM_LISTS:
            self.system_list(user_id, kind)
        self.db.commit()
        rows = self.db.execute(text(
            """
            SELECT c.collection_id, c.kind, c.name, c.description, c.is_public, c.is_featured, c.updated_at,
                   COUNT(ci.movie_id) AS size,
                   (ARRAY_AGG(ci.movie_id ORDER BY ci.added_at DESC) FILTER (WHERE ci.movie_id IS NOT NULL))[1:4]
            FROM app.collections c LEFT JOIN app.collection_items ci ON ci.collection_id = c.collection_id
            WHERE c.owner_user_id = :u
            GROUP BY c.collection_id
            ORDER BY CASE c.kind WHEN 'WATCHLIST' THEN 0 WHEN 'FAVORITES' THEN 1 ELSE 2 END, c.updated_at DESC
            """
        ), {"u": user_id}).all()
        return [
            {"collection_id": r[0], "kind": r[1], "name": r[2], "description": r[3], "is_public": r[4],
             "is_featured": r[5], "updated_at": r[6], "size": int(r[7]), "preview_ids": list(r[8] or [])}
            for r in rows
        ]

    # ------------------------------------------------------ collections
    def create(self, user_id: int, name: str, description: str | None, is_public: bool) -> Collection:
        name = (name or "").strip()
        if not name:
            raise LibraryError("Tên bộ sưu tập không được để trống")
        count = self.db.execute(text(
            "SELECT COUNT(*) FROM app.collections WHERE owner_user_id = :u AND kind = 'CUSTOM'"), {"u": user_id}).scalar()
        if count >= 50:
            raise LibraryError("Tối đa 50 bộ sưu tập")
        item = Collection(owner_user_id=user_id, kind="CUSTOM", name=name[:120], description=description,
                          is_public=is_public)
        self.db.add(item)
        self.db.commit()
        return item

    def get_visible(self, collection_id: int, viewer_user_id: int | None, is_admin: bool = False) -> Collection:
        item = self.db.get(Collection, collection_id)
        if item is None or not (item.is_public or item.owner_user_id == viewer_user_id or is_admin):
            raise LibraryError("Bộ sưu tập không tồn tại")
        return item

    def get_owned(self, collection_id: int, user_id: int) -> Collection:
        item = self.db.get(Collection, collection_id)
        if item is None or item.owner_user_id != user_id:
            raise LibraryError("Bộ sưu tập không tồn tại")
        return item

    def update(self, collection_id: int, user_id: int, **fields) -> Collection:
        item = self.get_owned(collection_id, user_id)
        if item.kind != "CUSTOM" and ("name" in fields or "is_public" in fields):
            raise LibraryError("Không thể đổi tên hoặc chia sẻ danh sách hệ thống")
        if fields.get("name") is not None:
            if not fields["name"].strip():
                raise LibraryError("Tên bộ sưu tập không được để trống")
            item.name = fields["name"].strip()[:120]
        if "description" in fields:
            item.description = fields["description"]
        if fields.get("is_public") is not None:
            item.is_public = bool(fields["is_public"])
            if not item.is_public:
                item.is_featured = False
        self.db.execute(text("UPDATE app.collections SET updated_at = NOW() WHERE collection_id = :c"),
                        {"c": collection_id})
        self.db.commit()
        return item

    def delete(self, collection_id: int, user_id: int) -> None:
        item = self.get_owned(collection_id, user_id)
        if item.kind != "CUSTOM":
            raise LibraryError("Không thể xóa danh sách hệ thống")
        self.db.delete(item)
        self.db.commit()

    def featured(self, limit: int = 12) -> list[dict]:
        rows = self.db.execute(text(
            """
            SELECT c.collection_id, c.name, c.description, COALESCE(u.display_name, 'Biên tập viên'),
                   COUNT(ci.movie_id),
                   (ARRAY_AGG(ci.movie_id ORDER BY ci.added_at DESC) FILTER (WHERE ci.movie_id IS NOT NULL))[1:12]
            FROM app.collections c
            JOIN core.users u ON u.user_id = c.owner_user_id
            LEFT JOIN app.collection_items ci ON ci.collection_id = c.collection_id
            WHERE c.is_featured
            GROUP BY c.collection_id, u.display_name
            ORDER BY c.updated_at DESC LIMIT :l
            """
        ), {"l": limit}).all()
        return [{"collection_id": r[0], "name": r[1], "description": r[2], "owner": r[3], "size": int(r[4]),
                 "preview_ids": list(r[5] or [])} for r in rows]

    def set_featured(self, collection_id: int, featured: bool) -> Collection:
        item = self.db.get(Collection, collection_id)
        if item is None or item.kind != "CUSTOM":
            raise LibraryError("Bộ sưu tập không tồn tại")
        if featured:
            item.is_public = True
        item.is_featured = featured
        self.db.commit()
        return item

    # ------------------------------------------------------------ flags
    def flags(self, user_id: int | None, movie_ids: list[int]) -> dict[int, dict]:
        if not user_id or not movie_ids:
            return {}
        ids = list({int(m) for m in movie_ids})
        out = {m: {"in_watchlist": False, "in_favorites": False, "my_rating": None} for m in ids}
        for movie_id, kind in self.db.execute(text(
            "SELECT ci.movie_id, c.kind FROM app.collection_items ci JOIN app.collections c "
            "ON c.collection_id = ci.collection_id WHERE c.owner_user_id = :u "
            "AND c.kind IN ('WATCHLIST', 'FAVORITES') AND ci.movie_id = ANY(:ids)"), {"u": user_id, "ids": ids}):
            out[int(movie_id)]["in_watchlist" if kind == "WATCHLIST" else "in_favorites"] = True
        for movie_id, rating in self.db.execute(text(
            "SELECT DISTINCT ON (movie_id) movie_id, rating::float8 FROM core.interactions "
            "WHERE user_id = :u AND event_type = 'RATING' AND movie_id = ANY(:ids) "
            "ORDER BY movie_id, occurred_at DESC, interaction_id DESC"), {"u": user_id, "ids": ids}):
            out[int(movie_id)]["my_rating"] = rating
        return out

    def collections_with_movie(self, user_id: int, movie_id: int) -> list[int]:
        return list(self.db.execute(text(
            "SELECT c.collection_id FROM app.collections c JOIN app.collection_items ci "
            "ON ci.collection_id = c.collection_id WHERE c.owner_user_id = :u AND ci.movie_id = :m"),
            {"u": user_id, "m": movie_id}).scalars())
