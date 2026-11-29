import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, EVENT_LABELS, fmtDate, fmtNum, genreIds, movieMeta, timeAgo, trailerEmbed } from "../api.js";
import { useAuth } from "../auth.jsx";
import { ChartCard, HBarChart } from "../components/Charts.jsx";
import { Avatar } from "../components/Header.jsx";
import { Icon } from "../components/Icon.jsx";
import { MovieRow } from "../components/MovieCard.jsx";
import { Poster, posterGradient } from "../components/Poster.jsx";
import { Empty, ErrorNotice, Modal, Spinner, StarRating, useMovieState, useToast } from "../ui.jsx";

function AddToCollection({ movieId, inCollections, onClose, onChanged }) {
  const toast = useToast();
  const [lists, setLists] = useState(null);
  const [name, setName] = useState("");
  const load = useCallback(() => api("/me/lists").then((d) => setLists(d.filter((c) => c.kind === "CUSTOM"))), []);
  useEffect(() => { load(); }, [load]);
  const toggle = async (c, checked) => {
    try {
      if (checked) await api(`/collections/${c.collection_id}/items`, { method: "POST", body: { movie_id: movieId } });
      else await api(`/collections/${c.collection_id}/items/${movieId}`, { method: "DELETE" });
      onChanged();
    } catch (err) { toast(err.message, "error"); }
  };
  const create = async (e) => {
    e.preventDefault();
    if (!name.trim()) return;
    const created = await api("/collections", { method: "POST", body: { name: name.trim() } });
    await api(`/collections/${created.collection_id}/items`, { method: "POST", body: { movie_id: movieId } });
    setName("");
    toast(`Đã thêm vào “${created.name}”`, "good");
    load();
    onChanged();
  };
  return (
    <Modal title="Thêm vào bộ sưu tập" onClose={onClose}>
      {!lists ? <Spinner /> : lists.length === 0 ? <p className="muted small">Bạn chưa có bộ sưu tập nào.</p> : (
        <div className="stack" style={{ gap: 8 }}>
          {lists.map((c) => (
            <label key={c.collection_id} className="check">
              <input type="checkbox" checked={inCollections.includes(c.collection_id)} onChange={(e) => toggle(c, e.target.checked)} />
              {c.name} <span className="muted tiny">({c.size} phim{c.is_public ? " · công khai" : ""})</span>
            </label>
          ))}
        </div>
      )}
      <form className="row" onSubmit={create}>
        <input className="input grow" placeholder="Tạo bộ sưu tập mới…" value={name} onChange={(e) => setName(e.target.value)} />
        <button className="btn primary" type="submit">Tạo</button>
      </form>
    </Modal>
  );
}

function ReviewItem({ review, onVote, onReport }) {
  const [revealed, setRevealed] = useState(!review.has_spoiler || review.is_mine);
  return (
    <article className="review">
      <div className="row">
        <Avatar name={review.author} color="sky" />
        <div className="grow">
          <div style={{ fontWeight: 600 }}>{review.author} {review.is_mine && <span className="tag accent">Của bạn</span>}
            {review.status === "HIDDEN" && <span className="tag bad">Đã bị ẩn</span>}</div>
          <div className="tiny muted">{timeAgo(review.created_at)}{review.updated_at !== review.created_at ? " · đã sửa" : ""}</div>
        </div>
        {review.rating && <StarRating value={review.rating} readOnly size={14} />}
      </div>
      {review.title && <b>{review.title}</b>}
      <div className={revealed ? "spoiler" : "spoiler hidden"} onClick={() => setRevealed(true)}>
        <p className="spoiler-text text-2" style={{ whiteSpace: "pre-wrap" }}>{review.content}</p>
        {!revealed && <div className="spoiler-cover"><span className="btn sm"><Icon name="eye" size={14} /> Có tiết lộ nội dung — nhấn để xem</span></div>}
      </div>
      {review.moderation_note && review.is_mine && <div className="notice warn small">Ghi chú kiểm duyệt: {review.moderation_note}</div>}
      {!review.is_mine && (
        <div className="review-actions">
          <button className={review.voted ? "on" : ""} onClick={() => onVote(review)}><Icon name="thumbsUp" size={14} /> Hữu ích ({review.helpful_count})</button>
          <button onClick={() => onReport(review)}><Icon name="flag" size={14} /> Báo cáo</button>
        </div>
      )}
    </article>
  );
}

function Reviews({ movieId, myReview, onSaved }) {
  const { user } = useAuth();
  const toast = useToast();
  const [sort, setSort] = useState("recent");
  const [data, setData] = useState(null);
  const [form, setForm] = useState({ content: "", title: "", rating: 0, has_spoiler: false });
  const [editing, setEditing] = useState(false);

  const load = useCallback(() => api(`/movies/${movieId}/reviews`, { params: { sort } }).then(setData).catch(() => {}), [movieId, sort]);
  useEffect(() => { load(); }, [load]);
  useEffect(() => {
    setForm(myReview ? { content: myReview.content, title: myReview.title || "", rating: myReview.rating || 0,
      has_spoiler: myReview.has_spoiler } : { content: "", title: "", rating: 0, has_spoiler: false });
  }, [myReview]);

  const save = async (e) => {
    e.preventDefault();
    try {
      await api(`/movies/${movieId}/review`, { method: "PUT", body: { ...form, rating: form.rating || null } });
      toast(form.rating ? "Đã lưu đánh giá — điểm sao được dùng để cập nhật gợi ý" : "Đã lưu đánh giá", "good");
      setEditing(false);
      load();
      onSaved();
    } catch (err) { toast(err.message, "error"); }
  };
  const remove = async () => {
    await api(`/movies/${movieId}/review`, { method: "DELETE" });
    toast("Đã xóa đánh giá", "good");
    load();
    onSaved();
  };
  const vote = async (review) => {
    if (!user) return toast("Hãy đăng nhập để bình chọn");
    try { await api(`/reviews/${review.review_id}/helpful`, { method: "POST" }); load(); } catch (err) { toast(err.message, "error"); }
  };
  const report = async (review) => {
    if (!user) return toast("Hãy đăng nhập để báo cáo");
    const reason = window.prompt("Lý do báo cáo đánh giá này?", "Spam hoặc nội dung không phù hợp");
    if (!reason) return;
    try { await api(`/reviews/${review.review_id}/report`, { method: "POST", body: { reason } }); toast("Đã gửi báo cáo cho quản trị viên", "good"); }
    catch (err) { toast(err.message, "error"); }
  };

  const showForm = user && (!myReview || editing);
  return (
    <section className="card">
      <div className="card-title">
        <h2><Icon name="message" size={20} /> Đánh giá của khán giả</h2>
        <div className="row small muted">
          {data && <span>{data.total} đánh giá{data.average_rating ? ` · trung bình ${data.average_rating}★` : ""}</span>}
          <select className="select" style={{ width: "auto" }} value={sort} onChange={(e) => setSort(e.target.value)}>
            <option value="recent">Mới nhất</option>
            <option value="helpful">Hữu ích nhất</option>
          </select>
        </div>
      </div>
      {!user && <p className="muted small"><Link to="/login" style={{ color: "var(--accent)" }}>Đăng nhập</Link> để viết đánh giá.</p>}
      {showForm && (
        <form className="stack" style={{ gap: 10, marginBottom: 12 }} onSubmit={save}>
          <div className="row between">
            <span className="small text-2">Điểm của bạn (tùy chọn)</span>
            <StarRating value={form.rating} onRate={(n) => setForm({ ...form, rating: n })} size={22} />
          </div>
          <input className="input" placeholder="Tiêu đề (tùy chọn)" maxLength={150} value={form.title}
            onChange={(e) => setForm({ ...form, title: e.target.value })} />
          <textarea className="textarea" required maxLength={5000} placeholder="Bạn thấy bộ phim thế nào?" value={form.content}
            onChange={(e) => setForm({ ...form, content: e.target.value })} />
          <div className="row between">
            <label className="check"><input type="checkbox" checked={form.has_spoiler} onChange={(e) => setForm({ ...form, has_spoiler: e.target.checked })} />
              Có tiết lộ nội dung (spoiler)</label>
            <div className="row">
              {editing && <button type="button" className="btn ghost" onClick={() => setEditing(false)}>Hủy</button>}
              <button className="btn primary" type="submit">{myReview ? "Cập nhật" : "Đăng đánh giá"}</button>
            </div>
          </div>
        </form>
      )}
      {user && myReview && !editing && (
        <div className="row" style={{ marginBottom: 8 }}>
          <button className="btn sm ghost" onClick={() => setEditing(true)}><Icon name="edit" size={14} /> Sửa đánh giá của tôi</button>
          <button className="btn sm danger" onClick={remove}><Icon name="trash" size={14} /> Xóa</button>
        </div>
      )}
      {!data ? <Spinner /> : data.items.length === 0 ? <Empty icon="message" title="Chưa có đánh giá nào">Hãy là người đầu tiên!</Empty> :
        data.items.map((r) => <ReviewItem key={r.review_id} review={r} onVote={vote} onReport={report} />)}
    </section>
  );
}

export default function MovieDetailPage() {
  const { movieId } = useParams();
  const { user, isAdmin } = useAuth();
  const toast = useToast();
  const [movie, setMovie] = useState(null);
  const [error, setError] = useState(null);
  const [collecting, setCollecting] = useState(false);
  const [genreMap, setGenreMap] = useState({});
  const state = useMovieState(movie);
  useEffect(() => { genreIds().then(setGenreMap).catch(() => {}); }, []);

  const load = useCallback(() => api(`/movies/${movieId}`).then((d) => { setMovie(d); setError(null); }).catch(setError), [movieId]);
  useEffect(() => { setMovie(null); load(); }, [load]);
  useEffect(() => {
    if (user) api("/interactions", { method: "POST", body: { movie_id: Number(movieId), event_type: "CLICK",
      idempotency_key: `click-${movieId}-${Math.floor(Date.now() / 60000)}` } }).catch(() => {});
  }, [movieId, user]);

  const send = async (event_type, message) => {
    if (!user) return toast("Hãy đăng nhập để dùng chức năng này");
    try {
      const r = await api("/interactions", { method: "POST", body: { movie_id: Number(movieId), event_type } });
      const refresh = r.items?.[0]?.refresh;
      toast(refresh?.triggered ? `${message} · gợi ý đã được điều chỉnh theo lựa chọn của bạn` : message, "good");
      load();
    } catch (err) { toast(err.message, "error"); }
  };

  if (error) return <ErrorNotice error={error} />;
  if (!movie) return <Spinner />;
  const embed = trailerEmbed(movie.trailer_url);
  const dist = [5, 4, 3, 2, 1].map((r) => ({ label: `${r} ★`, value: (movie.rating_distribution[String(r) + ".0"] || 0) +
    (movie.rating_distribution[String(r - 0.5)] || 0) }));
  const lastEvents = movie.my_interactions.slice(0, 6);

  return (
    <div className="stack-lg">
      <section className="detail-hero">
        <div className="backdrop" style={{ background: posterGradient(movie) }} />
        <div className="detail-grid">
          <Poster movie={movie} />
          <div className="stack" style={{ alignContent: "start" }}>
            <div className="row">
              {movie.is_new && <span className="tag accent">Phim mới</span>}
              {movie.kid_safe && <span className="tag good">Phù hợp trẻ em</span>}
              {movie.is_hidden && <span className="tag bad">Đang ẩn</span>}
            </div>
            <h1 style={{ fontSize: "2.2rem" }}>{movie.display_title}</h1>
            {movie.display_title !== movie.title && <div className="muted small">Tên gốc: {movie.title}</div>}
            <div className="muted">{movieMeta(movie)}</div>
            <div className="tags">{movie.genres.map((g) => (
              genreMap[g] ? <Link key={g} className="tag" to={`/explore?genre_ids=${genreMap[g]}`}>{g}</Link>
                : <span key={g} className="tag">{g}</span>
            ))}</div>
            <div className="facts">
              <div className="fact"><b>{movie.rating_mean != null ? `${movie.rating_mean.toFixed(2)}★` : "—"}</b><span>Điểm trung bình</span></div>
              <div className="fact"><b>{movie.quality != null ? movie.quality.toFixed(2) : "—"}</b><span>Chất lượng (Bayesian)</span></div>
              <div className="fact"><b>{fmtNum(movie.rating_count)}</b><span>Lượt đánh giá</span></div>
              <div className="fact"><b>{movie.review_summary.total}</b><span>Bài review</span></div>
            </div>
            <div className="detail-actions">
              <StarRating value={state.my_rating || 0} onRate={async (n) => { await state.rate(n); load(); }} size={26} className="big-stars" />
              <button className={`btn ghost ${state.in_watchlist ? "on" : ""}`} onClick={state.toggleWatchlist}>
                <Icon name="bookmark" size={16} filled={state.in_watchlist} /> {state.in_watchlist ? "Đã lưu" : "Xem sau"}</button>
              <button className={`btn ghost ${state.in_favorites ? "on" : ""}`} onClick={state.toggleFavorite}
                style={state.in_favorites ? { color: "var(--heart)" } : undefined}>
                <Icon name="heart" size={16} filled={state.in_favorites} /> Yêu thích</button>
              <button className="btn ghost" onClick={() => send("LIKE", "Đã ghi nhận: bạn thích phim này")}><Icon name="thumbsUp" size={16} /></button>
              <button className="btn ghost" onClick={() => send("DISLIKE", "Đã ghi nhận: bạn không thích phim này")}><Icon name="thumbsDown" size={16} /></button>
              <button className="btn ghost" onClick={() => send("VIEW", "Đã đánh dấu là đã xem")}><Icon name="eye" size={16} /> Đã xem</button>
              {user && <button className="btn ghost" onClick={() => setCollecting(true)}><Icon name="plus" size={16} /> Bộ sưu tập</button>}
              {isAdmin && <Link className="btn ghost" to={`/admin/movies?edit=${movie.movie_id}`}><Icon name="edit" size={16} /> Sửa (CMS)</Link>}
            </div>
            <p style={{ color: "#dfe2ea", maxWidth: 760 }}>{movie.overview ||
              "Chưa có mô tả cho phim này. Dữ liệu MovieLens chỉ gồm tên, năm và thể loại — quản trị viên có thể bổ sung mô tả, poster, trailer, đạo diễn và diễn viên."}</p>
            {(movie.directors.length > 0 || movie.cast.length > 0) && (
              <dl className="people">
                {movie.directors.length > 0 && <><dt>Đạo diễn</dt><dd>{movie.directors.join(", ")}</dd></>}
                {movie.cast.length > 0 && <><dt>Diễn viên</dt><dd>{movie.cast.join(", ")}</dd></>}
              </dl>
            )}
          </div>
        </div>
      </section>

      <div className="layout-main-side">
        <div className="stack-lg">
          {movie.trailer_url && (
            <section className="stack">
              <h2>Trailer</h2>
              {embed ? <iframe className="trailer" src={embed} title={`Trailer ${movie.display_title}`} allowFullScreen
                allow="accelerometer; encrypted-media; picture-in-picture" referrerPolicy="strict-origin-when-cross-origin" /> :
                <a className="btn ghost" href={movie.trailer_url} target="_blank" rel="noopener noreferrer"><Icon name="external" size={16} /> Mở trailer</a>}
            </section>
          )}
          <Reviews movieId={Number(movieId)} myReview={movie.my_review} onSaved={load} />
        </div>
        <div className="stack">
          <ChartCard title="Phân bố điểm đánh giá" subtitle={`${fmtNum(dist.reduce((a, d) => a + d.value, 0))} lượt (toàn bộ dữ liệu)`}
            table={{ columns: [{ key: "label", label: "Mức điểm" }, { key: "value", label: "Lượt", num: true, format: fmtNum }], rows: dist }}>
            <HBarChart data={dist} />
          </ChartCard>
          {user && (
            <section className="card">
              <h3 style={{ marginBottom: 10 }}>Tương tác của bạn</h3>
              {lastEvents.length === 0 ? <p className="muted small">Chưa có tương tác nào với phim này.</p> : (
                <div className="stack" style={{ gap: 8 }}>
                  {lastEvents.map((e) => (
                    <div key={e.interaction_id} className="row between small">
                      <span>{EVENT_LABELS[e.event_type]}{e.rating ? ` ${e.rating}★` : ""}</span>
                      <span className="muted">{fmtDate(e.occurred_at, true)}</span>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}
        </div>
      </div>

      <MovieRow title="Người xem phim này cũng thích" subtitle="Những phim được cùng nhóm khán giả đánh giá tương tự"
        items={movie.similar_cf} />
      <MovieRow title="Cùng thể loại & thời kỳ" subtitle="Thể loại giống nhau, năm phát hành gần nhau"
        items={movie.similar_content} />
      {collecting && <AddToCollection movieId={movie.movie_id} inCollections={movie.my_collections}
        onClose={() => setCollecting(false)} onChanged={load} />}
    </div>
  );
}
