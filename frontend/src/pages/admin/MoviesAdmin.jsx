import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, fmtNum } from "../../api.js";
import { Icon } from "../../components/Icon.jsx";
import { Poster } from "../../components/Poster.jsx";
import { Modal, Spinner, useToast } from "../../ui.jsx";

const EMPTY = { title: "", release_year: "", genre_ids: [], overview: "", poster_url: "", trailer_url: "", directors: "",
  cast: "", runtime_minutes: "", country: "", age_rating: "", is_hidden: false };

function completeness(m) {
  const fields = [m.poster_url, m.overview, m.runtime_minutes, m.country];
  return fields.filter(Boolean).length;
}

function MovieEditor({ movieId, genres, onClose, onSaved }) {
  const toast = useToast();
  const [form, setForm] = useState(movieId ? null : EMPTY);
  useEffect(() => {
    if (!movieId) return;
    api(`/movies/${movieId}`).then((m) => setForm({
      title: m.title, release_year: m.release_year || "", overview: m.overview || "", poster_url: m.poster_url || "",
      trailer_url: m.trailer_url || "", directors: m.directors.join(", "), cast: m.cast.join(", "),
      runtime_minutes: m.runtime_minutes || "", country: m.country || "", age_rating: m.age_rating || "", is_hidden: m.is_hidden,
      genre_ids: genres.filter((g) => m.genres.includes(g.name)).map((g) => g.genre_id),
    })).catch((err) => toast(err.message, "error"));
  }, [movieId, genres, toast]);

  const set = (key) => (e) => setForm({ ...form, [key]: e.target.type === "checkbox" ? e.target.checked : e.target.value });
  const split = (text) => text.split(",").map((s) => s.trim()).filter(Boolean);
  const save = async () => {
    const body = {
      title: form.title.trim(), release_year: form.release_year ? Number(form.release_year) : null, genre_ids: form.genre_ids,
      overview: form.overview.trim() || null, poster_url: form.poster_url.trim() || null, trailer_url: form.trailer_url.trim() || null,
      directors: split(form.directors), cast: split(form.cast), runtime_minutes: form.runtime_minutes ? Number(form.runtime_minutes) : null,
      country: form.country.trim() || null, age_rating: form.age_rating.trim() || null,
    };
    try {
      if (movieId) await api(`/movies/${movieId}`, { method: "PATCH", body: { ...body, is_hidden: form.is_hidden } });
      else await api("/movies", { method: "POST", body });
      toast(movieId ? "Đã lưu thay đổi" : "Đã thêm phim — đặc trưng và thông báo được xử lý ở nền", "good");
      onSaved();
    } catch (err) { toast(err.message, "error"); }
  };

  return (
    <Modal title={movieId ? "Sửa thông tin phim" : "Thêm phim mới"} onClose={onClose}
      footer={form && <><button className="btn ghost" onClick={onClose}>Hủy</button>
        <button className="btn primary" disabled={!form.title.trim() || form.genre_ids.length === 0} onClick={save}>Lưu</button></>}>
      {!form ? <Spinner /> : (
        <div className="stack" style={{ gap: 12 }}>
          <div className="filter-pair" style={{ gridTemplateColumns: "2fr 1fr" }}>
            <label className="field">Tên phim *<input className="input" value={form.title} onChange={set("title")} /></label>
            <label className="field">Năm<input className="input" type="number" value={form.release_year} onChange={set("release_year")} /></label>
          </div>
          <div className="field">Thể loại *
            <div className="chips">
              {genres.map((g) => (
                <button key={g.genre_id} type="button" className={form.genre_ids.includes(g.genre_id) ? "chip on" : "chip"}
                  onClick={() => setForm({ ...form, genre_ids: form.genre_ids.includes(g.genre_id)
                    ? form.genre_ids.filter((x) => x !== g.genre_id) : [...form.genre_ids, g.genre_id] })}>{g.name}</button>
              ))}
            </div>
          </div>
          <label className="field">Mô tả<textarea className="textarea" value={form.overview} onChange={set("overview")} /></label>
          <label className="field">Ảnh poster (URL https)<input className="input" value={form.poster_url} onChange={set("poster_url")} placeholder="https://…" /></label>
          <label className="field">Trailer (YouTube / Vimeo)<input className="input" value={form.trailer_url} onChange={set("trailer_url")} placeholder="https://www.youtube.com/watch?v=…" /></label>
          <label className="field">Đạo diễn (phân cách bằng dấu phẩy)<input className="input" value={form.directors} onChange={set("directors")} /></label>
          <label className="field">Diễn viên (phân cách bằng dấu phẩy)<input className="input" value={form.cast} onChange={set("cast")} /></label>
          <div className="grid-3" style={{ gap: 10 }}>
            <label className="field">Thời lượng (phút)<input className="input" type="number" value={form.runtime_minutes} onChange={set("runtime_minutes")} /></label>
            <label className="field">Quốc gia<input className="input" value={form.country} onChange={set("country")} /></label>
            <label className="field">Phân loại tuổi<input className="input" value={form.age_rating} onChange={set("age_rating")} placeholder="P, T13, T16, T18…" /></label>
          </div>
          {movieId && <label className="check"><input type="checkbox" checked={form.is_hidden} onChange={set("is_hidden")} />
            Ẩn phim (không xuất hiện trong tìm kiếm và gợi ý)</label>}
        </div>
      )}
    </Modal>
  );
}

export default function MoviesAdmin() {
  const toast = useToast();
  const [params, setParams] = useSearchParams();
  const [genres, setGenres] = useState([]);
  const [q, setQ] = useState("");
  const [sort, setSort] = useState("newest");
  const [data, setData] = useState(null);
  const editing = params.get("edit");

  const load = useCallback(() => api("/movies", { params: { q, sort: q ? "relevance" : sort, include_hidden: true, limit: 50 } })
    .then(setData).catch((err) => toast(err.message, "error")), [q, sort, toast]);
  useEffect(() => { api("/genres").then(setGenres).catch(() => {}); }, []);
  useEffect(() => { const t = setTimeout(load, 250); return () => clearTimeout(t); }, [load]);

  const openEditor = (id) => setParams(id ? { edit: id } : {});
  const remove = async (m) => {
    if (!window.confirm(`Xóa vĩnh viễn “${m.display_title}”?`)) return;
    try {
      await api(`/movies/${m.movie_id}`, { method: "DELETE" });
      toast("Đã xóa phim", "good");
      load();
    } catch (err) {
      if (err.status === 409 && window.confirm(`${err.message}. Ẩn phim này?`)) {
        await api(`/movies/${m.movie_id}`, { method: "PATCH", body: { is_hidden: true } });
        toast("Đã ẩn phim", "good");
        load();
      } else if (err.status !== 409) toast(err.message, "error");
    }
  };

  return (
    <div className="stack">
      <div className="page-head" style={{ marginBottom: 0 }}>
        <div>
          <h1>Kho phim</h1>
          <p>Thêm, sửa, ẩn hoặc xóa phim; bổ sung poster, trailer, mô tả, đạo diễn và diễn viên.</p>
        </div>
        <button className="btn primary" onClick={() => openEditor("new")}><Icon name="plus" size={16} /> Thêm phim</button>
      </div>
      <div className="row">
        <div className="search" style={{ display: "block", maxWidth: 420 }}>
          <Icon name="search" size={18} />
          <input className="input" placeholder="Tìm theo tên, đạo diễn, diễn viên…" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
        <select className="select" style={{ width: "auto" }} value={sort} onChange={(e) => setSort(e.target.value)} disabled={Boolean(q)}>
          <option value="newest">Mới thêm</option><option value="popular">Phổ biến</option><option value="title">Tên A → Z</option>
        </select>
        {data && <span className="muted small">{fmtNum(data.total)} phim</span>}
      </div>
      {!data ? <Spinner /> : (
        <div className="card table-wrap" style={{ padding: 0 }}>
          <table className="table">
            <thead><tr><th></th><th>Phim</th><th>Thể loại</th><th className="num">Lượt đánh giá</th><th>Metadata</th><th>Trạng thái</th><th></th></tr></thead>
            <tbody>
              {data.items.map((m) => (
                <tr key={m.movie_id}>
                  <td className="thumb"><Poster movie={m} /></td>
                  <td><Link to={`/movies/${m.movie_id}`} style={{ fontWeight: 600 }}>{m.display_title}</Link>
                    <div className="tiny muted">#{m.movie_id} · {m.release_year || "—"}</div></td>
                  <td className="small text-2">{m.genres.join(", ")}</td>
                  <td className="num">{fmtNum(m.rating_count)}</td>
                  <td><span className={`tag ${completeness(m) >= 3 ? "good" : completeness(m) ? "warn" : ""}`}>{completeness(m)}/4</span></td>
                  <td>{m.is_hidden ? <span className="tag bad">Đang ẩn</span> : m.is_new ? <span className="tag accent">Mới</span> : <span className="tag">Hiển thị</span>}</td>
                  <td className="nowrap">
                    <button className="icon-btn" title="Sửa" onClick={() => openEditor(m.movie_id)}><Icon name="edit" size={17} /></button>
                    <button className="icon-btn" title="Xóa" onClick={() => remove(m)}><Icon name="trash" size={17} /></button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {editing && <MovieEditor movieId={editing === "new" ? null : Number(editing)} genres={genres}
        onClose={() => openEditor(null)} onSaved={() => { openEditor(null); load(); }} />}
    </div>
  );
}
