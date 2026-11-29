import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, fmtNum, movieMeta } from "../api.js";
import { Icon } from "../components/Icon.jsx";
import { RatingBadge } from "../components/MovieCard.jsx";
import { Poster } from "../components/Poster.jsx";
import { ErrorNotice, Spinner, Tabs, useMovieState } from "../ui.jsx";

const DESCRIPTIONS = {
  trending: "Mức quan tâm gần đây, có suy giảm theo thời gian — hoạt động trong 14 ngày qua được ưu tiên.",
  top_rated: "Xếp theo điểm Bayesian: phim cần đủ nhiều lượt đánh giá mới đứng đầu.",
  popular: "Nhiều lượt đánh giá nhất.",
  new_releases: "Năm phát hành gần nhất trong kho phim.",
  recently_added: "Phim vừa được thêm vào hệ thống.",
  hidden_gems: "Điểm trung bình từ 4.0 nhưng ít người biết (30–300 lượt).",
};

function RankItem({ movie, rank }) {
  const state = useMovieState(movie);
  return (
    <div className={rank <= 3 ? "rank-item top" : "rank-item"}>
      <span className="n">{rank}</span>
      <Link to={`/movies/${movie.movie_id}`}><Poster movie={movie} /></Link>
      <div style={{ minWidth: 0, display: "grid", gap: 4 }}>
        <Link to={`/movies/${movie.movie_id}`} style={{ fontWeight: 700 }}>{movie.display_title}</Link>
        <div className="movie-meta"><span>{movieMeta(movie)}</span><RatingBadge movie={movie} /><span>{fmtNum(movie.rating_count)} lượt</span></div>
        <div className="tags">{movie.genres.map((g) => <span key={g} className="tag">{g}</span>)}</div>
      </div>
      <div className="row">
        <button className={`icon-btn ${state.in_watchlist ? "on" : ""}`} onClick={state.toggleWatchlist} title="Xem sau" aria-pressed={state.in_watchlist}>
          <Icon name="bookmark" size={18} filled={state.in_watchlist} />
        </button>
        <button className={`icon-btn ${state.in_favorites ? "on" : ""}`} onClick={state.toggleFavorite} title="Yêu thích" aria-pressed={state.in_favorites}
          style={state.in_favorites ? { color: "var(--heart)" } : undefined}>
          <Icon name="heart" size={18} filled={state.in_favorites} />
        </button>
      </div>
    </div>
  );
}

export default function ChartsPage() {
  const { chartKey = "trending" } = useParams();
  const navigate = useNavigate();
  const [charts, setCharts] = useState([]);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => { api("/charts").then(setCharts).catch(() => {}); }, []);
  useEffect(() => {
    setData(null);
    api(`/charts/${chartKey}`, { params: { limit: 50 } }).then(setData).catch(setError);
  }, [chartKey]);

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1><Icon name="trophy" size={26} /> Bảng xếp hạng</h1>
          <p>{DESCRIPTIONS[chartKey]}</p>
        </div>
      </div>
      <Tabs tabs={charts.map((c) => [c.key, c.title])} value={chartKey} onChange={(k) => navigate(`/charts/${k}`)} />
      <ErrorNotice error={error} />
      {!data ? <Spinner /> : (
        <div className="rank-list">
          {data.items.map((m, i) => <RankItem key={m.movie_id} movie={m} rank={i + 1} />)}
        </div>
      )}
    </div>
  );
}
