const TOKEN_KEY = "mr_token";

export function getToken() {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable: session-only login */
  }
}

export class ApiError extends Error {
  constructor(status, detail) {
    super(typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : "Lỗi");
    this.status = status;
    this.detail = detail;
  }
}

export async function api(path, { method = "GET", body, params } = {}) {
  const url = new URL(`/api/v1${path}`, window.location.origin);
  Object.entries(params || {}).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "" && v !== false) url.searchParams.set(k, v);
  });
  const headers = { "Content-Type": "application/json" };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(url, { method, headers, body: body !== undefined ? JSON.stringify(body) : undefined });
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!response.ok) {
    if (response.status === 401) setToken(null);
    throw new ApiError(response.status, data?.detail ?? response.statusText);
  }
  return data;
}

/* --------------------------------------------------------------- labels */
export const POOL_LABELS = { PREFERENCE: "Sở thích dài hạn", EXPLORATION: "Khám phá", NEW: "Phim mới" };
export const GROUP_LABELS = {
  UNEXPLORED: "Thể loại mới với bạn",
  ADJACENT: "Gần sở thích",
  DISTANT: "Khác biệt",
  SESSION: "Xu hướng trong phiên",
  CONTEXT: "Hợp ngữ cảnh",
};
export const STATUS_LABELS = {
  INTERESTED: ["Quan tâm", "good"],
  WEAK_INTEREST: ["Quan tâm ít", "warn"],
  DISINTERESTED: ["Không quan tâm", "bad"],
  UNKNOWN: ["Chưa đủ dữ liệu", ""],
};
export const EVENT_LABELS = { RATING: "Đánh giá", VIEW: "Đã xem", CLICK: "Xem chi tiết", LIKE: "Thích", DISLIKE: "Không thích" };
export const STRATEGY_LABELS = {
  CF: "Collaborative Filtering",
  FOLD_IN: "Cá nhân hóa tăng dần (fold-in)",
  COLD_START: "Người dùng mới (phổ biến & chất lượng)",
};

export function reasonText(reason) {
  if (!reason) return "";
  const genres = reason.genres?.length ? reason.genres.join(", ") : "";
  switch (reason.type) {
    case "SIMILAR_TO_SESSION":
      return `Vì bạn vừa xem “${reason.title}”`;
    case "SESSION_TREND":
      return `Bạn đang quan tâm ${genres} trong phiên này`;
    case "EXPLORE_UNEXPLORED":
      return `Thử thể loại mới: ${genres}`;
    case "EXPLORE_ADJACENT":
      return `Gần với gu của bạn: ${genres}`;
    case "EXPLORE_DISTANT":
      return `Một chút khác biệt: ${genres}`;
    case "EXPLORE_CONTEXT":
      return `Hợp với lựa chọn hiện tại: ${genres}`;
    case "NEW_MOVIE":
      return `Phim mới thuộc ${genres}`;
    case "POPULAR_QUALITY":
      return `Được yêu thích và đánh giá cao${genres ? ` · ${genres}` : ""}`;
    default:
      return genres ? `Hợp sở thích lâu dài: ${genres}` : "Hợp sở thích lâu dài";
  }
}

/* ------------------------------------------------------------ formatting */
/* Vietnamese locale everywhere: decimal comma, dot as thousands separator. */
const vi1 = (n) => n.toLocaleString("vi-VN", { maximumFractionDigits: 1 });

export function fmtNum(value) {
  if (value === null || value === undefined) return "—";
  const n = Number(value);
  if (Math.abs(n) >= 1e6) return `${vi1(n / 1e6)}M`;
  if (Math.abs(n) >= 1e4) return `${vi1(n / 1e3)}K`;
  return n.toLocaleString("vi-VN");
}

export function fmtPct(value) {
  if (value === null || value === undefined) return "—";
  return `${vi1(Number(value) * 100)}%`;
}

export function fmtDate(value, withTime = false) {
  if (!value) return "";
  const d = new Date(value);
  return withTime ? d.toLocaleString("vi-VN") : d.toLocaleDateString("vi-VN");
}

export function timeAgo(value) {
  const diff = (Date.now() - new Date(value).getTime()) / 1000;
  if (diff < 60) return "vừa xong";
  if (diff < 3600) return `${Math.floor(diff / 60)} phút trước`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} giờ trước`;
  if (diff < 86400 * 30) return `${Math.floor(diff / 86400)} ngày trước`;
  return fmtDate(value);
}

export function movieMeta(movie) {
  return [movie.release_year, movie.runtime_minutes ? `${movie.runtime_minutes} phút` : null, movie.country, movie.age_rating]
    .filter(Boolean)
    .join(" · ");
}

/** Only recognised video hosts are embedded; anything else becomes a plain link. */
export function trailerEmbed(url) {
  if (!url) return null;
  const yt = url.match(/(?:youtube\.com\/(?:watch\?v=|embed\/|shorts\/)|youtu\.be\/)([A-Za-z0-9_-]{6,15})/);
  if (yt) return `https://www.youtube-nocookie.com/embed/${yt[1]}`;
  const vimeo = url.match(/vimeo\.com\/(\d{5,12})/);
  if (vimeo) return `https://player.vimeo.com/video/${vimeo[1]}`;
  return null;
}

export const AVATAR_COLORS = {
  indigo: "#4f46e5", rose: "#e11d48", amber: "#d97706", emerald: "#059669",
  sky: "#0284c7", violet: "#7c3aed", orange: "#ea580c", teal: "#0d9488",
};

export const GENRE_GRADIENTS = {
  Action: ["#b91c1c", "#f97316"],
  Adventure: ["#0f766e", "#65a30d"],
  Animation: ["#7c3aed", "#ec4899"],
  "Children's": ["#ea580c", "#f472b6"],
  Comedy: ["#d97706", "#eab308"],
  Crime: ["#111827", "#991b1b"],
  Documentary: ["#334155", "#0f766e"],
  Drama: ["#1e3a8a", "#6d28d9"],
  Fantasy: ["#5b21b6", "#0891b2"],
  "Film-Noir": ["#0b0b0b", "#52525b"],
  Horror: ["#050505", "#7f1d1d"],
  Musical: ["#9d174d", "#f472b6"],
  Mystery: ["#1e1b4b", "#4338ca"],
  Romance: ["#9f1239", "#fb7185"],
  "Sci-Fi": ["#0c4a6e", "#06b6d4"],
  Thriller: ["#1c1917", "#b45309"],
  War: ["#3f3f46", "#4d7c0f"],
  Western: ["#78350f", "#d97706"],
};

/* Genre name -> id (cached for the session). */
let genreCache = null;
export async function genreIds() {
  if (!genreCache) {
    genreCache = api("/genres").then((list) => Object.fromEntries(list.map((g) => [g.name, g.genre_id])))
      .catch((err) => { genreCache = null; throw err; });
  }
  return genreCache;
}
