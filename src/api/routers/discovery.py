"""Charts, themed / featured / personal collections, moods and personal lists."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.api.dependencies.viewer import Viewer, get_optional_viewer, get_viewer
from src.core.database import get_db
from src.schemas.api import CollectionIn, CollectionItemIn, CollectionPatch
from src.services.catalog_index import CHARTS
from src.services.discovery_service import DiscoveryService
from src.services.interaction_processing import InteractionInput, InteractionProcessor
from src.services.library_service import LibraryError, LibraryService

charts_router = APIRouter()
collections_router = APIRouter()
library_router = APIRouter()


# ------------------------------------------------------------------ charts
@charts_router.get("")
def list_charts():
    return [{"key": k, "title": v} for k, v in CHARTS.items()]


@charts_router.get("/{key}")
def get_chart(key: str, limit: int = Query(30, ge=1, le=100), db: Session = Depends(get_db),
              viewer: Viewer = Depends(get_optional_viewer)):
    try:
        return DiscoveryService(db).chart(key, kids=viewer.is_kids, limit=limit, user_id=viewer.user_id)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown chart")


# ------------------------------------------------------------- collections
def _collection_view(db: Session, collection, viewer: Viewer, offset: int = 0, limit: int = 100) -> dict:
    library = LibraryService(db)
    discovery = DiscoveryService(db)
    rows = library.items(collection.collection_id, offset, limit)
    excluded = discovery.excluded_for_viewer(viewer.is_kids)
    ids = [r[0] for r in rows if r[0] not in excluded]
    notes = {r[0]: {"added_at": r[1], "note": r[2]} for r in rows}
    items = discovery.cards_for_ids(ids, viewer.user_id)
    for item in items:
        item.update(notes.get(item["movie_id"], {}))
    return {"collection_id": collection.collection_id, "kind": collection.kind, "name": collection.name,
            "description": collection.description, "is_public": collection.is_public,
            "is_featured": collection.is_featured, "is_mine": collection.owner_user_id == viewer.user_id,
            "updated_at": collection.updated_at, "items": items}


@collections_router.get("")
def browse_collections(db: Session = Depends(get_db), viewer: Viewer = Depends(get_optional_viewer)):
    """Editorial (featured) collections and automatic themed collections."""
    discovery = DiscoveryService(db)
    featured = LibraryService(db).featured()
    for item in featured:
        item["items"] = discovery.cards_for_ids(
            [m for m in item.pop("preview_ids") if m not in discovery.excluded_for_viewer(viewer.is_kids)],
            viewer.user_id)
    return {"featured": featured, "themes": discovery.themes(kids=viewer.is_kids, user_id=viewer.user_id)}


@collections_router.get("/themes/{key}")
def theme(key: str, limit: int = Query(48, ge=1, le=100), db: Session = Depends(get_db),
          viewer: Viewer = Depends(get_optional_viewer)):
    try:
        return DiscoveryService(db).theme(key, kids=viewer.is_kids, limit=limit, user_id=viewer.user_id)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown theme")


@collections_router.post("", status_code=status.HTTP_201_CREATED)
def create_collection(request: CollectionIn, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    try:
        item = LibraryService(db).create(viewer.user_id, request.name, request.description, request.is_public)
    except LibraryError as exc:
        raise HTTPException(422, str(exc))
    return _collection_view(db, item, viewer)


@collections_router.get("/{collection_id}")
def get_collection(collection_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_optional_viewer),
                   offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500)):
    try:
        item = LibraryService(db).get_visible(collection_id, viewer.user_id, viewer.is_admin)
    except LibraryError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    return _collection_view(db, item, viewer, offset, limit)


@collections_router.patch("/{collection_id}")
def update_collection(collection_id: int, request: CollectionPatch, db: Session = Depends(get_db),
                      viewer: Viewer = Depends(get_viewer)):
    try:
        item = LibraryService(db).update(collection_id, viewer.user_id, **request.model_dump(exclude_unset=True))
    except LibraryError as exc:
        raise HTTPException(422, str(exc))
    return _collection_view(db, item, viewer)


@collections_router.delete("/{collection_id}")
def delete_collection(collection_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    try:
        LibraryService(db).delete(collection_id, viewer.user_id)
    except LibraryError as exc:
        raise HTTPException(422, str(exc))
    return {"deleted": collection_id}


@collections_router.post("/{collection_id}/items", status_code=status.HTTP_201_CREATED)
def add_item(collection_id: int, request: CollectionItemIn, db: Session = Depends(get_db),
             viewer: Viewer = Depends(get_viewer)):
    library = LibraryService(db)
    try:
        added = library.add(library.get_owned(collection_id, viewer.user_id), request.movie_id, request.note)
        db.commit()
    except LibraryError as exc:
        raise HTTPException(422, str(exc))
    return {"added": added}


@collections_router.delete("/{collection_id}/items/{movie_id}")
def remove_item(collection_id: int, movie_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    library = LibraryService(db)
    try:
        removed = library.remove(library.get_owned(collection_id, viewer.user_id), movie_id)
        db.commit()
    except LibraryError as exc:
        raise HTTPException(422, str(exc))
    return {"removed": removed}


# ------------------------------------------------------------- my library
LIST_KINDS = {"watchlist": "WATCHLIST", "favorites": "FAVORITES"}


@library_router.get("/lists")
def my_lists(db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    lists = LibraryService(db).overview(viewer.user_id)
    discovery = DiscoveryService(db)
    for item in lists:
        item["preview"] = discovery.cards_for_ids(item.pop("preview_ids"))
    return lists


@library_router.get("/{kind}")
def my_list(kind: str, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer),
            offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=500)):
    if kind not in LIST_KINDS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown list")
    library = LibraryService(db)
    collection = library.system_list(viewer.user_id, LIST_KINDS[kind])
    db.commit()
    return _collection_view(db, collection, viewer, offset, limit)


@library_router.put("/{kind}/{movie_id}")
def add_to_list(kind: str, movie_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    if kind not in LIST_KINDS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown list")
    library = LibraryService(db)
    try:
        added = library.add(library.system_list(viewer.user_id, LIST_KINDS[kind]), movie_id)
        db.commit()
    except LibraryError as exc:
        raise HTTPException(422, str(exc))
    signal = None
    if kind == "favorites" and added:
        # A favourite is an explicit positive signal for the recommender (LIKE event).
        result = InteractionProcessor(db).record(viewer.user_id, [InteractionInput(
            movie_id=movie_id, event_type="LIKE", source_record_key=f"app:{viewer.user_id}:fav:{movie_id}")])
        signal = {"session_id": result.session_id, "refreshes": result.refreshes}
    return {"added": added, "recommender_signal": signal}


@library_router.delete("/{kind}/{movie_id}")
def remove_from_list(kind: str, movie_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    if kind not in LIST_KINDS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown list")
    library = LibraryService(db)
    removed = library.remove(library.system_list(viewer.user_id, LIST_KINDS[kind]), movie_id)
    db.commit()
    return {"removed": removed}
