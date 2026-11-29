import { useRef } from "react";
import { Link } from "react-router-dom";
import { GROUP_LABELS, reasonText } from "../api.js";
import { StarRating, useMovieState } from "../ui.jsx";
import { Icon } from "./Icon.jsx";
import { Poster } from "./Poster.jsx";

export function RatingBadge({ movie }) {
  if (movie.rating_mean == null) return <span className="muted">Chưa có đánh giá</span>;
  return (
    <span className="rating" title={`${movie.rating_count} lượt đánh giá`}>
      <Icon name="star" size={13} filled /> {Number(movie.rating_mean).toFixed(1)}
    </span>
  );
}

/**
 * A movie card. `item` is a recommendation item (with reason / pool) when shown
 * in a recommendation row; `rank` prints a big rank number (charts).
 */
export function MovieCard({ movie, item, rank, showReason = true }) {
  const state = useMovieState(movie);
  const reason = item?.reason ? reasonText(item.reason) : null;
  return (
    <article className="movie-card">
      <Link to={`/movies/${movie.movie_id}`} style={{ position: "relative" }} aria-label={movie.display_title}>
        <Poster movie={movie} />
        <div className="corner">
          {item?.is_new_since_last && <span className="tag fresh">Mới</span>}
          {item?.pool_type === "EXPLORATION" && <span className="tag violet">{GROUP_LABELS[item.exploration_group] || "Khám phá"}</span>}
          {(item?.pool_type === "NEW" || movie.is_new) && <span className="tag accent">Phim mới</span>}
        </div>
        {rank && <span className="rank-num">{rank}</span>}
      </Link>
      <div className="overlay" style={{ aspectRatio: "2 / 3", bottom: "auto" }}>
        <div className="overlay-actions">
          <button className={`overlay-btn watch ${state.in_watchlist ? "on" : ""}`} onClick={state.toggleWatchlist}
            title={state.in_watchlist ? "Bỏ khỏi Xem sau" : "Thêm vào Xem sau"} aria-pressed={state.in_watchlist}>
            <Icon name="bookmark" size={16} filled={state.in_watchlist} />
          </button>
          <button className={`overlay-btn fav ${state.in_favorites ? "on" : ""}`} onClick={state.toggleFavorite}
            title={state.in_favorites ? "Bỏ khỏi Yêu thích" : "Yêu thích"} aria-pressed={state.in_favorites}>
            <Icon name="heart" size={16} filled={state.in_favorites} />
          </button>
        </div>
        <div className="overlay-stars">
          <StarRating value={state.my_rating || 0} onRate={state.rate} size={17} />
        </div>
      </div>
      <div style={{ display: "grid", gap: 4 }}>
        <Link to={`/movies/${movie.movie_id}`} className="movie-title" title={movie.display_title}>{movie.display_title}</Link>
        <div className="movie-meta">
          {movie.release_year && <span>{movie.release_year}</span>}
          <RatingBadge movie={movie} />
          {state.my_rating ? <span className="rating" title="Điểm của bạn"><Icon name="user" size={12} /> {state.my_rating}</span> : null}
        </div>
        {showReason && reason && (
          <div className="reason" title={reason}><Icon name="sparkle" size={13} /><span>{reason}</span></div>
        )}
      </div>
    </article>
  );
}

export function MovieRow({ title, subtitle, more, items, renderItem, ranked = false, empty = null, loading = false }) {
  const ref = useRef(null);
  const scroll = (dir) => ref.current?.scrollBy({ left: dir * ref.current.clientWidth * 0.85, behavior: "smooth" });
  if (!loading && (!items || items.length === 0)) return empty;
  return (
    <section className="section">
      <div className="section-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <div className="sub">{subtitle}</div>}
        </div>
        {more}
      </div>
      <div className="row-wrap">
        <button className="row-arrow left" onClick={() => scroll(-1)} aria-label="Cuộn trái"><Icon name="left" size={18} /></button>
        <div className={`movie-row ${ranked ? "ranked" : ""}`} ref={ref}>
          {loading
            ? Array.from({ length: 7 }).map((_, i) => <div key={i} className="skeleton" style={{ aspectRatio: "2 / 3" }} />)
            : items.map((it, i) => renderItem ? renderItem(it, i) : <MovieCard key={it.movie_id} movie={it} rank={ranked ? i + 1 : undefined} />)}
        </div>
        <button className="row-arrow right" onClick={() => scroll(1)} aria-label="Cuộn phải"><Icon name="right" size={18} /></button>
      </div>
    </section>
  );
}

export function MovieGrid({ movies }) {
  return (
    <div className="movie-grid">
      {movies.map((m) => <MovieCard key={m.movie_id} movie={m} />)}
    </div>
  );
}
