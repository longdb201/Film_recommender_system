import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, EVENT_LABELS, fmtDate } from "../api.js";
import { Icon } from "../components/Icon.jsx";
import { MovieGrid } from "../components/MovieCard.jsx";
import { Poster } from "../components/Poster.jsx";
import { Empty, ErrorNotice, Modal, Spinner, StarRating, Tabs, useToast } from "../ui.jsx";
import { CollectionCard } from "./CollectionsPage.jsx";

const TABS = [["watchlist", "Xem sau"], ["favorites", "Yêu thích"], ["collections", "Bộ sưu tập"], ["history", "Lịch sử"], ["reviews", "Đánh giá của tôi"]];

function SystemList({ kind }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { setData(null); api(`/me/${kind}`).then(setData).catch(setError); }, [kind]);
  if (error) return <ErrorNotice error={error} />;
  if (!data) return <Spinner />;
  if (data.items.length === 0) {
    return kind === "watchlist"
      ? <Empty icon="bookmark" title="Danh sách Xem sau trống">Nhấn biểu tượng dấu trang trên một phim để lưu lại xem sau.</Empty>
      : <Empty icon="heart" title="Chưa có phim yêu thích">Phim yêu thích cũng được dùng làm tín hiệu tích cực cho gợi ý.</Empty>;
  }
  return <MovieGrid movies={data.items} />;
}

function Collections() {
  const toast = useToast();
  const navigate = useNavigate();
  const [lists, setLists] = useState(null);
  const [creating, setCreating] = useState(false);
  const [form, setForm] = useState({ name: "", description: "", is_public: false });
  const load = useCallback(() => api("/me/lists").then((d) => setLists(d.filter((c) => c.kind === "CUSTOM"))), []);
  useEffect(() => { load(); }, [load]);
  const create = async () => {
    try {
      const c = await api("/collections", { method: "POST", body: form });
      toast("Đã tạo bộ sưu tập", "good");
      navigate(`/collections/${c.collection_id}`);
    } catch (err) { toast(err.message, "error"); }
  };
  if (!lists) return <Spinner />;
  return (
    <div className="stack">
      <div className="row between">
        <p className="muted small">Tạo danh sách theo chủ đề riêng và chia sẻ công khai nếu muốn.</p>
        <button className="btn primary" onClick={() => setCreating(true)}><Icon name="plus" size={16} /> Bộ sưu tập mới</button>
      </div>
      {lists.length === 0 ? <Empty icon="folder" title="Chưa có bộ sưu tập">Ví dụ: “Phim cuối tuần”, “Kinh điển phải xem”.</Empty> : (
        <div className="collection-grid">
          {lists.map((c) => (
            <CollectionCard key={c.collection_id} to={`/collections/${c.collection_id}`} title={c.name} description={c.description}
              movies={c.preview} footer={`${c.size} phim · ${c.is_public ? "Công khai" : "Riêng tư"}${c.is_featured ? " · Nổi bật" : ""}`} />
          ))}
        </div>
      )}
      {creating && (
        <Modal title="Bộ sưu tập mới" onClose={() => setCreating(false)}
          footer={<><button className="btn ghost" onClick={() => setCreating(false)}>Hủy</button>
            <button className="btn primary" onClick={create} disabled={!form.name.trim()}>Tạo</button></>}>
          <label className="field">Tên<input className="input" autoFocus value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
          <label className="field">Mô tả<textarea className="textarea" value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} /></label>
          <label className="check"><input type="checkbox" checked={form.is_public} onChange={(e) => setForm({ ...form, is_public: e.target.checked })} /> Công khai</label>
        </Modal>
      )}
    </div>
  );
}

function History() {
  const [eventType, setEventType] = useState("");
  const [data, setData] = useState(null);
  useEffect(() => {
    setData(null);
    api("/users/me/interactions", { params: { limit: 200, event_type: eventType } }).then(setData).catch(() => setData({ items: [] }));
  }, [eventType]);
  return (
    <div className="stack">
      <div className="row">
        <span className="muted small">Loại tương tác</span>
        <select className="select" style={{ width: "auto" }} value={eventType} onChange={(e) => setEventType(e.target.value)}>
          <option value="">Tất cả</option>
          {Object.entries(EVENT_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
      </div>
      {!data ? <Spinner /> : data.items.length === 0 ? <Empty icon="clock" title="Chưa có lịch sử" /> : (
        <div className="table-wrap card" style={{ padding: 0 }}>
          <table className="table">
            <thead><tr><th>Phim</th><th>Tương tác</th><th>Điểm</th><th>Thời điểm</th></tr></thead>
            <tbody>
              {data.items.map((i) => (
                <tr key={i.interaction_id}>
                  <td><Link to={`/movies/${i.movie_id}`} style={{ fontWeight: 600 }}>{i.title}</Link> <span className="muted">{i.release_year}</span></td>
                  <td>{EVENT_LABELS[i.event_type] || i.event_type}</td>
                  <td>{i.rating ? <StarRating value={i.rating} readOnly size={13} /> : ""}</td>
                  <td className="muted">{fmtDate(i.occurred_at, true)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function MyReviews() {
  const [items, setItems] = useState(null);
  useEffect(() => { api("/me/reviews").then(setItems).catch(() => setItems([])); }, []);
  if (!items) return <Spinner />;
  if (items.length === 0) return <Empty icon="message" title="Bạn chưa viết đánh giá nào" />;
  return (
    <div className="stack">
      {items.map((r) => (
        <div key={r.review_id} className="card row" style={{ alignItems: "flex-start", gap: 16 }}>
          <Link to={`/movies/${r.movie_id}`} style={{ width: 70, flex: "none" }}>
            <Poster movie={{ movie_id: r.movie_id, display_title: r.movie_title, genres: [] }} />
          </Link>
          <div className="stack grow" style={{ gap: 6 }}>
            <div className="row between">
              <Link to={`/movies/${r.movie_id}`} style={{ fontWeight: 700 }}>{r.movie_title}</Link>
              <div className="row">
                {r.status === "HIDDEN" && <span className="tag bad">Đã bị ẩn</span>}
                {r.has_spoiler && <span className="tag warn">Spoiler</span>}
                {r.rating && <StarRating value={r.rating} readOnly size={14} />}
              </div>
            </div>
            {r.title && <b>{r.title}</b>}
            <p className="text-2 small" style={{ whiteSpace: "pre-wrap" }}>{r.content}</p>
            <span className="tiny muted">{fmtDate(r.updated_at, true)} · {r.helpful_count} lượt thấy hữu ích</span>
          </div>
        </div>
      ))}
    </div>
  );
}

export default function LibraryPage() {
  const { tab = "watchlist" } = useParams();
  const navigate = useNavigate();
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1><Icon name="folder" size={26} /> Thư viện của tôi</h1>
          <p>Danh sách xem sau, phim yêu thích, bộ sưu tập, lịch sử và đánh giá — đồng bộ trên mọi thiết bị.</p>
        </div>
      </div>
      <Tabs tabs={TABS} value={tab} onChange={(k) => navigate(`/library/${k}`)} />
      {tab === "watchlist" && <SystemList kind="watchlist" />}
      {tab === "favorites" && <SystemList kind="favorites" />}
      {tab === "collections" && <Collections />}
      {tab === "history" && <History />}
      {tab === "reviews" && <MyReviews />}
    </div>
  );
}
