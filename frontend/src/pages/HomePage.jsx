import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, movieMeta, reasonText } from "../api.js";
import { useAuth } from "../auth.jsx";
import { Icon } from "../components/Icon.jsx";
import { MovieCard, MovieRow } from "../components/MovieCard.jsx";
import { Poster, posterGradient } from "../components/Poster.jsx";
import { ErrorNotice, StarRating, useMovieState } from "../ui.jsx";

const MOOD_EMOJI = { happy: "😄", touching: "😢", chill: "🍃", thrill: "⚡", mind: "🧩", adventure: "🧭", romantic: "💞", family: "👨‍👩‍👧" };

function Hero({ movie, item, kicker, children }) {
  const state = useMovieState(movie);
  return (
    <section className="hero">
      <div className="hero-bg" style={{ background: posterGradient(movie) }} />
      <div className="hero-inner">
        <div className="stack">
          <span className="kicker"><Icon name="sparkle" size={14} /> {kicker}</span>
          <h1>{movie.display_title}</h1>
          <div className="row">
            <span className="text-2">{movieMeta(movie)}</span>
            {movie.rating_mean != null && (
              <span className="rating"><Icon name="star" size={15} filled /> {movie.rating_mean.toFixed(1)}
                <span className="muted small">({movie.rating_count} lượt)</span></span>
            )}
          </div>
          <div className="tags">{movie.genres.map((g) => <span key={g} className="tag">{g}</span>)}</div>
          {item && <p className="lead">{reasonText(item.reason)}</p>}
          {children}
          <div className="row" style={{ marginTop: 6 }}>
            <Link to={`/movies/${movie.movie_id}`} className="btn primary lg"><Icon name="play" size={16} filled /> Xem chi tiết</Link>
            <button className="btn ghost lg" style={{ color: "#fff", borderColor: "rgba(255,255,255,0.3)" }} onClick={state.toggleWatchlist}>
              <Icon name={state.in_watchlist ? "check" : "plus"} size={16} /> {state.in_watchlist ? "Đã trong Xem sau" : "Xem sau"}
            </button>
            <StarRating value={state.my_rating || 0} onRate={state.rate} size={22} className="big-stars" />
          </div>
        </div>
        <Poster movie={movie} />
      </div>
    </section>
  );
}

function MoodSection() {
  const [moods, setMoods] = useState([]);
  const [selected, setSelected] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  useEffect(() => { api("/recommendations/moods").then(setMoods).catch(() => {}); }, []);
  const pick = async (key) => {
    if (selected === key) { setSelected(null); setResult(null); return; }
    setSelected(key);
    setLoading(true);
    try {
      setResult(await api(`/recommendations/mood/${key}`, { params: { limit: 14 } }));
    } finally {
      setLoading(false);
    }
  };
  return (
    <section className="section">
      <div className="section-head">
        <div>
          <h2>Hôm nay bạn muốn xem gì?</h2>
          <div className="sub">Chọn tâm trạng — danh sách được lọc theo ngữ cảnh và xếp hạng theo gu riêng của bạn</div>
        </div>
      </div>
      <div className="moods">
        {moods.map((m) => (
          <button key={m.key} className={selected === m.key ? "mood on" : "mood"} onClick={() => pick(m.key)} aria-pressed={selected === m.key}>
            <span className="emoji">{MOOD_EMOJI[m.key] || "🎬"}</span>
            <b>{m.label}</b>
            <span>{m.description}</span>
          </button>
        ))}
      </div>
      {selected && (
        <MovieRow title={result?.mood ? `Gợi ý cho tâm trạng “${result.mood.label}”` : "Đang chọn phim…"}
          subtitle={result?.mood ? `Thể loại: ${result.mood.genres.join(", ")}` : null}
          items={result?.items || []} loading={loading}
          renderItem={(it) => <MovieCard key={it.movie.movie_id} movie={it.movie} item={it} />} />
      )}
    </section>
  );
}

function PersonalHome() {
  const [recs, setRecs] = useState(null);
  const [because, setBecause] = useState([]);
  const [error, setError] = useState(null);
  const [updated, setUpdated] = useState(false);
  const timer = useRef(null);

  const loadRecs = useCallback(async (afterInteraction = false) => {
    try {
      const data = await api("/recommendations", { params: { limit: 14 } });
      setRecs(data);
      setUpdated(afterInteraction);
      setError(null);
      if (afterInteraction) api("/recommendations/because").then(setBecause).catch(() => {});
    } catch (err) {
      setError(err);
    }
  }, []);

  useEffect(() => {
    loadRecs();
    api("/recommendations/because").then(setBecause).catch(() => {});
    const onStale = () => {
      clearTimeout(timer.current);
      timer.current = setTimeout(() => loadRecs(true), 500);
    };
    window.addEventListener("recommendations-stale", onStale);
    return () => window.removeEventListener("recommendations-stale", onStale);
  }, [loadRecs]);

  const top = recs?.items?.[0];
  return (
    <div className="stack-lg">
      <ErrorNotice error={error} />
      {top ? <Hero movie={top.movie} item={top} kicker="Gợi ý hàng đầu cho bạn" /> : !error && <div className="skeleton" style={{ height: 360 }} />}
      <MovieRow title="Dành riêng cho bạn" loading={!recs && !error}
        subtitle={updated ? "Đã cập nhật theo đánh giá vừa rồi — phim gắn nhãn “Mới” vừa xuất hiện" :
          "Kết hợp sở thích dài hạn, phiên xem hiện tại và khám phá thể loại mới"}
        more={<Link to="/stats/session" className="more">Vì sao? →</Link>}
        items={recs?.items?.slice(1) || []}
        renderItem={(it) => <MovieCard key={it.movie.movie_id} movie={it.movie} item={it} />} />
      <MoodSection />
      {because.map((row) => (
        <MovieRow key={row.seed.movie_id} title={`Vì bạn đã thích “${row.seed.display_title}”`}
          subtitle="Những người thích phim này cũng đánh giá cao" items={row.items} />
      ))}
      <PublicRows />
    </div>
  );
}

function PublicRows() {
  const [trending, setTrending] = useState(null);
  const [top, setTop] = useState(null);
  const [recent, setRecent] = useState(null);
  const [collections, setCollections] = useState(null);
  useEffect(() => {
    api("/charts/trending", { params: { limit: 15 } }).then(setTrending).catch(() => {});
    api("/charts/top_rated", { params: { limit: 15 } }).then(setTop).catch(() => {});
    api("/charts/recently_added", { params: { limit: 15 } }).then(setRecent).catch(() => {});
    api("/collections").then(setCollections).catch(() => {});
  }, []);
  return (
    <>
      <MovieRow title="Thịnh hành" subtitle="Được quan tâm nhiều nhất gần đây" ranked loading={!trending}
        items={trending?.items?.slice(0, 10) || []} more={<Link to="/charts/trending" className="more">Bảng xếp hạng →</Link>} />
      <MovieRow title="Đánh giá cao nhất" subtitle="Điểm Bayesian — đã cân bằng số lượt đánh giá" loading={!top}
        items={top?.items || []} more={<Link to="/charts/top_rated" className="more">Xem tất cả →</Link>} />
      {(collections?.featured || []).map((c) => (
        <MovieRow key={c.collection_id} title={c.name} subtitle={c.description || `Tuyển chọn bởi ${c.owner}`} items={c.items}
          more={<Link to={`/collections/${c.collection_id}`} className="more">Mở bộ sưu tập →</Link>} />
      ))}
      {(collections?.themes || []).slice(0, 4).map((t) => (
        <MovieRow key={t.key} title={t.name} subtitle={t.description} items={t.items}
          more={<Link to={`/collections/theme/${t.key}`} className="more">Xem thêm →</Link>} />
      ))}
      <MovieRow title="Mới cập nhật" subtitle="Phim vừa được thêm vào hệ thống" items={recent?.items || []} loading={!recent} />
    </>
  );
}

function GuestHome() {
  const [top, setTop] = useState(null);
  useEffect(() => { api("/charts/top_rated", { params: { limit: 1 } }).then((d) => setTop(d.items[0])).catch(() => {}); }, []);
  return (
    <div className="stack-lg">
      {top ? (
        <Hero movie={top} kicker="Hệ thống gợi ý phim cá nhân hóa">
          <p className="lead">
            Đăng ký để nhận danh sách phim học từ gu của riêng bạn, tự điều chỉnh ngay trong phiên xem và
            chủ động gợi ý những thể loại bạn chưa từng thử.
          </p>
          <div className="row">
            <Link to="/register" className="btn primary">Tạo tài khoản miễn phí</Link>
            <Link to="/login" className="btn ghost" style={{ color: "#fff", borderColor: "rgba(255,255,255,0.3)" }}>Đăng nhập</Link>
          </div>
        </Hero>
      ) : <div className="skeleton" style={{ height: 360 }} />}
      <PublicRows />
    </div>
  );
}

export default function HomePage() {
  const { user, loading } = useAuth();
  if (loading) return null;
  return user ? <PersonalHome /> : <GuestHome />;
}
