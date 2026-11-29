import { useState } from "react";
import { GENRE_GRADIENTS } from "../api.js";

export function posterGradient(movie) {
  const genres = movie?.genres || [];
  const first = GENRE_GRADIENTS[genres[0]] || ["#334155", "#1e293b"];
  const second = GENRE_GRADIENTS[genres[1]];
  const shift = ((movie?.movie_id || 0) * 37) % 60;
  return `linear-gradient(${120 + shift}deg, ${first[0]} 0%, ${second ? second[1] : first[1]} 100%)`;
}

/** Real poster when the CMS provides one, otherwise a generated genre poster. */
export function Poster({ movie, className = "" }) {
  const [broken, setBroken] = useState(false);
  const title = movie?.display_title || movie?.title || "";
  if (movie?.poster_url && !broken) {
    return (
      <div className={`poster ${className}`}>
        <img src={movie.poster_url} alt={`Poster ${title}`} loading="lazy" onError={() => setBroken(true)} />
      </div>
    );
  }
  return (
    <div className={`poster gen ${className}`} style={{ background: posterGradient(movie) }} role="img"
      aria-label={`Poster ${title}`}>
      <span className="poster-genre">{(movie?.genres || [])[0] || "Phim"}</span>
      <span className="poster-title">{title}</span>
      <span className="poster-year">{movie?.release_year || ""}</span>
    </div>
  );
}
