import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { useAuth } from "./auth.jsx";
import { Icon } from "./components/Icon.jsx";

/* ------------------------------------------------------------------ toast */
const ToastContext = createContext(() => {});

export function ToastProvider({ children }) {
  const [toasts, setToasts] = useState([]);
  const push = useCallback((message, kind = "info") => {
    const id = Math.random().toString(36).slice(2);
    setToasts((t) => [...t, { id, message, kind }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 4200);
  }, []);
  return (
    <ToastContext.Provider value={push}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.kind}`}>{t.message}</div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  return useContext(ToastContext);
}

/* ------------------------------------------------------------------ theme */
export function useTheme() {
  const [theme, setThemeState] = useState(() => document.documentElement.getAttribute("data-theme") || "dark");
  const setTheme = (next) => {
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("mr_theme", next);
    } catch {
      /* ignore */
    }
    setThemeState(next);
  };
  return [theme, () => setTheme(theme === "dark" ? "light" : "dark")];
}

/* ------------------------------------------- movie state shared by cards */
const EVENT = "movie-state";

export function emitMovieState(movieId, patch) {
  window.dispatchEvent(new CustomEvent(EVENT, { detail: { movieId, patch } }));
}

/** Watchlist / favourite / rating state of one movie, kept in sync across cards. */
export function useMovieState(movie) {
  const { user } = useAuth();
  const toast = useToast();
  const [state, setState] = useState({
    in_watchlist: Boolean(movie?.in_watchlist),
    in_favorites: Boolean(movie?.in_favorites),
    my_rating: movie?.my_rating ?? null,
  });
  const id = movie?.movie_id;

  useEffect(() => {
    setState({ in_watchlist: Boolean(movie?.in_watchlist), in_favorites: Boolean(movie?.in_favorites),
      my_rating: movie?.my_rating ?? null });
  }, [id, movie?.in_watchlist, movie?.in_favorites, movie?.my_rating]);

  useEffect(() => {
    const handler = (e) => {
      if (e.detail.movieId === id) setState((s) => ({ ...s, ...e.detail.patch }));
    };
    window.addEventListener(EVENT, handler);
    return () => window.removeEventListener(EVENT, handler);
  }, [id]);

  const requireLogin = () => {
    if (!user) {
      toast("Hãy đăng nhập để dùng chức năng này");
      return false;
    }
    return true;
  };

  const toggle = async (kind) => {
    if (!requireLogin()) return;
    const key = kind === "watchlist" ? "in_watchlist" : "in_favorites";
    const next = !state[key];
    emitMovieState(id, { [key]: next });
    try {
      await api(`/me/${kind}/${id}`, { method: next ? "PUT" : "DELETE" });
      toast(next ? (kind === "watchlist" ? "Đã thêm vào Xem sau" : "Đã thêm vào Yêu thích") :
        (kind === "watchlist" ? "Đã bỏ khỏi Xem sau" : "Đã bỏ khỏi Yêu thích"), "good");
    } catch (err) {
      emitMovieState(id, { [key]: !next });
      toast(err.message, "error");
    }
  };

  const rate = async (rating) => {
    if (!requireLogin()) return null;
    const previous = state.my_rating;
    emitMovieState(id, { my_rating: rating });
    try {
      const result = await api("/interactions", { method: "POST",
        body: { movie_id: id, event_type: "RATING", rating, idempotency_key: `rate-${id}-${Date.now()}` } });
      const refresh = result.items?.[0]?.refresh;
      toast(refresh?.triggered ? `Đã đánh giá ${rating}★ · gợi ý đã được điều chỉnh theo lựa chọn của bạn`
        : `Đã đánh giá ${rating}★`, "good");
      window.dispatchEvent(new CustomEvent("recommendations-stale"));
      return result;
    } catch (err) {
      emitMovieState(id, { my_rating: previous });
      toast(err.message, "error");
      return null;
    }
  };

  return { ...state, toggleWatchlist: () => toggle("watchlist"), toggleFavorite: () => toggle("favorites"), rate };
}

/* ----------------------------------------------------------- small pieces */
export function Spinner() {
  return <div className="spinner" role="progressbar" aria-label="Đang tải" />;
}

export function Empty({ icon = "film", title, children }) {
  return (
    <div className="empty">
      <Icon name={icon} size={40} />
      <b>{title}</b>
      {children && <div className="small">{children}</div>}
    </div>
  );
}

export function ErrorNotice({ error }) {
  if (!error) return null;
  const text = error.status === 503 ? "Hệ thống gợi ý chưa được khởi tạo (chưa có snapshot hoạt động)." : error.message;
  return <div className="notice error"><Icon name="alert" size={18} />{text}</div>;
}

export function Modal({ title, onClose, children, footer }) {
  const ref = useRef(null);
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    ref.current?.focus();
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={title} tabIndex={-1} ref={ref}>
        <div className="row between">
          <h3>{title}</h3>
          <button className="icon-btn" onClick={onClose} aria-label="Đóng"><Icon name="x" size={18} /></button>
        </div>
        {children}
        {footer && <div className="row" style={{ justifyContent: "flex-end" }}>{footer}</div>}
      </div>
    </div>
  );
}

export function Tabs({ tabs, value, onChange }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map(([key, label]) => (
        <button key={key} role="tab" aria-selected={value === key} className={value === key ? "tab on" : "tab"}
          onClick={() => onChange(key)}>{label}</button>
      ))}
    </div>
  );
}

export function StarRating({ value = 0, onRate, size = 18, readOnly = false, className = "" }) {
  const [hover, setHover] = useState(0);
  const shown = hover || Math.round(value || 0);
  return (
    <span className={`stars ${className}`} onMouseLeave={() => setHover(0)} role="radiogroup" aria-label="Chấm điểm">
      {[1, 2, 3, 4, 5].map((n) => (
        <button key={n} type="button" className={shown >= n ? "star on" : "star"} disabled={readOnly}
          onMouseEnter={() => !readOnly && setHover(n)} onClick={(e) => { e.preventDefault(); e.stopPropagation(); onRate?.(n); }}
          aria-label={`${n} sao`} role="radio" aria-checked={Math.round(value || 0) === n}>
          <Icon name="star" size={size} filled />
        </button>
      ))}
    </span>
  );
}
