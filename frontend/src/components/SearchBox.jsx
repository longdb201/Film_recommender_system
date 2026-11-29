import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api.js";
import { Icon } from "./Icon.jsx";
import { Poster } from "./Poster.jsx";

/** Header search with autocomplete (keyboard friendly). */
export function SearchBox({ className = "" }) {
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [items, setItems] = useState([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const box = useRef(null);

  useEffect(() => {
    const q = query.trim();
    if (!q) {
      setItems([]);
      return undefined;
    }
    const timer = setTimeout(() => {
      api("/movies/suggest", { params: { q } }).then((d) => { setItems(d.items); setActive(-1); }).catch(() => setItems([]));
    }, 180);
    return () => clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    const close = (e) => { if (box.current && !box.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  const goSearch = () => {
    if (!query.trim()) return;
    setOpen(false);
    navigate(`/explore?q=${encodeURIComponent(query.trim())}`);
  };
  const goMovie = (movie) => {
    setOpen(false);
    setQuery("");
    navigate(`/movies/${movie.movie_id}`);
  };
  const onKey = (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setOpen(true); setActive((a) => Math.min(a + 1, items.length - 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((a) => Math.max(a - 1, -1)); }
    else if (e.key === "Enter") { e.preventDefault(); if (active >= 0 && items[active]) goMovie(items[active]); else goSearch(); }
    else if (e.key === "Escape") setOpen(false);
  };

  return (
    <div className={`search ${className}`} ref={box}>
      <Icon name="search" size={18} />
      <input className="input" type="search" placeholder="Tìm phim, đạo diễn, diễn viên…" value={query}
        onChange={(e) => { setQuery(e.target.value); setOpen(true); }} onFocus={() => setOpen(true)} onKeyDown={onKey}
        aria-label="Tìm kiếm phim" aria-autocomplete="list" aria-expanded={open && items.length > 0} role="combobox" />
      {open && query.trim() && (
        <div className="suggest" role="listbox">
          {items.length === 0 && <div className="muted small" style={{ padding: 10 }}>Không có gợi ý — nhấn Enter để tìm kiếm đầy đủ</div>}
          {items.map((m, i) => (
            <div key={m.movie_id} role="option" aria-selected={i === active} className={i === active ? "suggest-item on" : "suggest-item"}
              onMouseDown={(e) => { e.preventDefault(); goMovie(m); }} onMouseEnter={() => setActive(i)}>
              <Poster movie={m} />
              <div style={{ minWidth: 0 }}>
                <div style={{ fontWeight: 600, fontSize: "0.9rem" }}>{m.display_title}</div>
                <div className="muted tiny">{[m.release_year, (m.genres || []).slice(0, 2).join(", ")].filter(Boolean).join(" · ")}</div>
              </div>
              {m.rating_mean != null && (
                <span className="rating small" style={{ marginLeft: "auto" }}><Icon name="star" size={12} filled /> {m.rating_mean.toFixed(1)}</span>
              )}
            </div>
          ))}
          <div className="suggest-foot" onMouseDown={(e) => { e.preventDefault(); goSearch(); }}>
            Xem tất cả kết quả cho “{query.trim()}” →
          </div>
        </div>
      )}
    </div>
  );
}
