import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, fmtDate } from "../api.js";
import { Icon } from "../components/Icon.jsx";
import { MovieGrid } from "../components/MovieCard.jsx";
import { Poster } from "../components/Poster.jsx";
import { Empty, ErrorNotice, Modal, Spinner, useToast } from "../ui.jsx";

export function Collage({ movies }) {
  const shown = (movies || []).slice(0, 4);
  return (
    <div className="collage">
      {shown.map((m) => <Poster key={m.movie_id} movie={m} />)}
      {Array.from({ length: 4 - shown.length }).map((_, i) => <div key={i} className="poster blank" />)}
    </div>
  );
}

export function CollectionCard({ to, title, description, movies, footer }) {
  return (
    <Link to={to} className="collection-card">
      <Collage movies={movies} />
      <div>
        <h3>{title}</h3>
        {description && <p className="small muted" style={{ marginTop: 4 }}>{description}</p>}
      </div>
      {footer && <div className="tiny muted">{footer}</div>}
    </Link>
  );
}

export function CollectionsPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api("/collections").then(setData).catch(setError); }, []);
  return (
    <div className="stack-lg">
      <div className="page-head">
        <div>
          <h1><Icon name="layers" size={26} /> Bộ sưu tập</h1>
          <p>Tuyển tập do biên tập viên chọn và các chủ đề được tạo tự động từ thể loại, năm phát hành và chất lượng.</p>
        </div>
        <Link to="/library/collections" className="btn ghost"><Icon name="plus" size={16} /> Bộ sưu tập của tôi</Link>
      </div>
      <ErrorNotice error={error} />
      {!data ? <Spinner /> : (
        <>
          {data.featured.length > 0 && (
            <section className="section">
              <h2>Nổi bật</h2>
              <div className="collection-grid">
                {data.featured.map((c) => (
                  <CollectionCard key={c.collection_id} to={`/collections/${c.collection_id}`} title={c.name}
                    description={c.description} movies={c.items} footer={`${c.size} phim · bởi ${c.owner}`} />
                ))}
              </div>
            </section>
          )}
          <section className="section">
            <h2>Theo chủ đề</h2>
            <div className="collection-grid">
              {data.themes.map((t) => (
                <CollectionCard key={t.key} to={`/collections/theme/${t.key}`} title={t.name} description={t.description} movies={t.items} />
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  );
}

export function ThemePage() {
  const { themeKey } = useParams();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api(`/collections/themes/${themeKey}`, { params: { limit: 60 } }).then(setData).catch(setError); }, [themeKey]);
  if (error) return <ErrorNotice error={error} />;
  if (!data) return <Spinner />;
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <Link to="/collections" className="muted small">← Bộ sưu tập</Link>
          <h1 style={{ marginTop: 6 }}>{data.name}</h1>
          <p>{data.description} · {data.items.length} phim, xếp theo chất lượng</p>
        </div>
      </div>
      <MovieGrid movies={data.items} />
    </div>
  );
}

export function CollectionDetailPage() {
  const { collectionId } = useParams();
  const navigate = useNavigate();
  const toast = useToast();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [editing, setEditing] = useState(false);
  const [form, setForm] = useState({ name: "", description: "", is_public: false });

  const load = useCallback(() => api(`/collections/${collectionId}`).then((d) => {
    setData(d);
    setForm({ name: d.name, description: d.description || "", is_public: d.is_public });
  }).catch(setError), [collectionId]);
  useEffect(() => { load(); }, [load]);

  const save = async () => {
    try {
      await api(`/collections/${collectionId}`, { method: "PATCH", body: form });
      setEditing(false);
      toast("Đã lưu bộ sưu tập", "good");
      load();
    } catch (err) { toast(err.message, "error"); }
  };
  const remove = async (movieId) => {
    await api(`/collections/${collectionId}/items/${movieId}`, { method: "DELETE" });
    load();
  };
  const destroy = async () => {
    if (!window.confirm("Xóa bộ sưu tập này?")) return;
    await api(`/collections/${collectionId}`, { method: "DELETE" });
    toast("Đã xóa bộ sưu tập", "good");
    navigate("/library/collections");
  };
  const share = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      toast("Đã sao chép liên kết", "good");
    } catch { toast("Không sao chép được liên kết", "error"); }
  };

  if (error) return <ErrorNotice error={error} />;
  if (!data) return <Spinner />;
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <Link to={data.is_mine ? "/library/collections" : "/collections"} className="muted small">← Quay lại</Link>
          <h1 style={{ marginTop: 6 }}>{data.name}</h1>
          <p>{data.description || "Không có mô tả"} · {data.items.length} phim · cập nhật {fmtDate(data.updated_at)}
            {" · "}{data.is_public ? "Công khai" : "Riêng tư"}{data.is_featured ? " · Nổi bật" : ""}</p>
        </div>
        {data.is_mine && data.kind === "CUSTOM" && (
          <div className="row">
            {data.is_public && <button className="btn ghost" onClick={share}><Icon name="external" size={16} /> Chia sẻ</button>}
            <button className="btn ghost" onClick={() => setEditing(true)}><Icon name="edit" size={16} /> Sửa</button>
            <button className="btn danger" onClick={destroy}><Icon name="trash" size={16} /> Xóa</button>
          </div>
        )}
      </div>
      {data.items.length === 0 ? <Empty icon="folder" title="Bộ sưu tập trống">Thêm phim từ trang chi tiết phim.</Empty> : (
        <div className="movie-grid">
          {data.items.map((m) => (
            <div key={m.movie_id} style={{ display: "grid", gap: 6 }}>
              <Link to={`/movies/${m.movie_id}`}><Poster movie={m} /></Link>
              <Link to={`/movies/${m.movie_id}`} className="movie-title">{m.display_title}</Link>
              {m.note && <span className="tiny muted">“{m.note}”</span>}
              {data.is_mine && <button className="btn sm ghost" onClick={() => remove(m.movie_id)}>Bỏ khỏi bộ sưu tập</button>}
            </div>
          ))}
        </div>
      )}
      {editing && (
        <Modal title="Sửa bộ sưu tập" onClose={() => setEditing(false)}
          footer={<><button className="btn ghost" onClick={() => setEditing(false)}>Hủy</button><button className="btn primary" onClick={save}>Lưu</button></>}>
          <label className="field">Tên<input className="input" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
          <label className="field">Mô tả<textarea className="textarea" value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} /></label>
          <label className="check"><input type="checkbox" checked={form.is_public} onChange={(e) => setForm({ ...form, is_public: e.target.checked })} /> Công khai (ai có liên kết đều xem được)</label>
        </Modal>
      )}
    </div>
  );
}
