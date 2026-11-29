import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, fmtNum } from "../api.js";
import { useAuth } from "../auth.jsx";
import { Icon } from "../components/Icon.jsx";
import { MovieGrid } from "../components/MovieCard.jsx";
import { Empty, ErrorNotice, Spinner } from "../ui.jsx";

const PAGE = 30;
const DECADES = [1940, 1950, 1960, 1970, 1980, 1990, 2000];
const SORTS = [
  ["relevance", "Liên quan nhất"], ["popular", "Phổ biến"], ["quality", "Chất lượng (Bayesian)"],
  ["rating", "Điểm trung bình"], ["year", "Năm phát hành mới"], ["title", "Tên A → Z"], ["newest", "Mới thêm vào hệ thống"],
];
const FILTER_KEYS = ["q", "genre_ids", "genre_mode", "year_from", "year_to", "min_rating", "min_votes", "country", "max_runtime",
  "exclude_seen", "sort"];

export default function ExplorePage() {
  const { user } = useAuth();
  const [params, setParams] = useSearchParams();
  const [genres, setGenres] = useState([]);
  const [data, setData] = useState(null);
  const [extra, setExtra] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [draftQ, setDraftQ] = useState(params.get("q") || "");

  const query = useMemo(() => Object.fromEntries(FILTER_KEYS.map((k) => [k, params.get(k) || ""])), [params]);
  const selected = query.genre_ids ? query.genre_ids.split(",").map(Number) : [];

  useEffect(() => { api("/genres").then(setGenres).catch(() => {}); }, []);
  useEffect(() => { setDraftQ(params.get("q") || ""); }, [params]);
  useEffect(() => {
    setLoading(true);
    setExtra([]);
    api("/movies", { params: { ...query, sort: query.sort || (query.q ? "relevance" : "popular"), limit: PAGE } })
      .then((d) => { setData(d); setError(null); })
      .catch(setError)
      .finally(() => setLoading(false));
  }, [query]);

  const update = (patch) => {
    const next = new URLSearchParams(params);
    Object.entries(patch).forEach(([k, v]) => (v === "" || v === null || v === undefined || v === false ? next.delete(k) : next.set(k, v)));
    setParams(next, { replace: true });
  };
  const toggleGenre = (id) => {
    const next = selected.includes(id) ? selected.filter((g) => g !== id) : [...selected, id];
    update({ genre_ids: next.join(",") });
  };
  const loadMore = async () => {
    const offset = (data?.items.length || 0) + extra.length;
    const more = await api("/movies", { params: { ...query, sort: query.sort || (query.q ? "relevance" : "popular"), offset, limit: PAGE } });
    setExtra((e) => [...e, ...more.items]);
  };
  const activeCount = FILTER_KEYS.filter((k) => !["q", "sort", "genre_mode"].includes(k) && query[k]).length;
  const items = [...(data?.items || []), ...extra];

  return (
    <div className="layout-side">
      <aside className="card sticky filters" aria-label="Bộ lọc">
        <div className="row between">
          <h3><Icon name="filter" size={18} /> Bộ lọc {activeCount > 0 && <span className="tag accent">{activeCount}</span>}</h3>
          {activeCount > 0 && (
            <button className="chart-toggle" onClick={() => setParams(query.q ? { q: query.q } : {}, { replace: true })}>Xóa lọc</button>
          )}
        </div>
        <div>
          <h4>Thể loại</h4>
          <div className="chips">
            {genres.map((g) => (
              <button key={g.genre_id} className={selected.includes(g.genre_id) ? "chip on" : "chip"} onClick={() => toggleGenre(g.genre_id)}>
                {g.name}
              </button>
            ))}
          </div>
          {selected.length > 1 && (
            <div className="row" style={{ marginTop: 10 }}>
              <label className="check"><input type="radio" checked={query.genre_mode !== "all"} onChange={() => update({ genre_mode: "" })} /> Có ít nhất một</label>
              <label className="check"><input type="radio" checked={query.genre_mode === "all"} onChange={() => update({ genre_mode: "all" })} /> Có tất cả</label>
            </div>
          )}
        </div>
        <div>
          <h4>Năm phát hành</h4>
          <div className="filter-pair">
            <input className="input" type="number" placeholder="Từ" value={query.year_from} onChange={(e) => update({ year_from: e.target.value })} />
            <input className="input" type="number" placeholder="Đến" value={query.year_to} onChange={(e) => update({ year_to: e.target.value })} />
          </div>
          <div className="chips" style={{ marginTop: 8 }}>
            {DECADES.map((d) => (
              <button key={d} className={query.year_from === String(d) && query.year_to === String(d + 9) ? "chip on" : "chip"}
                onClick={() => update({ year_from: d, year_to: d + 9 })}>{String(d).slice(2)}s</button>
            ))}
          </div>
        </div>
        <div className="filter-pair">
          <label className="field">Điểm tối thiểu
            <select className="select" value={query.min_rating} onChange={(e) => update({ min_rating: e.target.value })}>
              <option value="">Bất kỳ</option>
              {["3", "3.5", "4", "4.5"].map((v) => <option key={v} value={v}>{v}+ ★</option>)}
            </select>
          </label>
          <label className="field">Lượt đánh giá
            <select className="select" value={query.min_votes} onChange={(e) => update({ min_votes: e.target.value })}>
              <option value="">Bất kỳ</option>
              {["20", "100", "500", "1000"].map((v) => <option key={v} value={v}>{fmtNum(v)}+</option>)}
            </select>
          </label>
        </div>
        <div className="filter-pair">
          <label className="field">Quốc gia
            <input className="input" placeholder="vd. Mỹ" value={query.country} onChange={(e) => update({ country: e.target.value })} />
          </label>
          <label className="field">Tối đa (phút)
            <input className="input" type="number" min="1" value={query.max_runtime} onChange={(e) => update({ max_runtime: e.target.value })} />
          </label>
        </div>
        <p className="tiny muted">Quốc gia và thời lượng chỉ áp dụng cho phim đã được quản trị viên bổ sung thông tin.</p>
        {user && (
          <label className="check"><input type="checkbox" checked={query.exclude_seen === "true"}
            onChange={(e) => update({ exclude_seen: e.target.checked ? "true" : "" })} /> Ẩn phim tôi đã xem / đánh giá</label>
        )}
      </aside>

      <section>
        <form className="row" style={{ marginBottom: 16 }} onSubmit={(e) => { e.preventDefault(); update({ q: draftQ.trim() }); }}>
          <div className="search" style={{ maxWidth: "none", display: "block" }}>
            <Icon name="search" size={18} />
            <input className="input" style={{ padding: "13px 16px 13px 42px", fontSize: "1rem" }} value={draftQ}
              onChange={(e) => setDraftQ(e.target.value)} placeholder="Tên phim (kể cả “Matrix, The”), đạo diễn, diễn viên, mô tả…" />
          </div>
          <button className="btn primary lg" type="submit">Tìm</button>
        </form>
        <div className="result-bar">
          <div>
            <h1 style={{ fontSize: "1.4rem" }}>{query.q ? `Kết quả cho “${query.q}”` : "Khám phá kho phim"}</h1>
            <div className="muted small">{data ? `${fmtNum(data.total)} phim phù hợp` : "Đang tải…"}</div>
          </div>
          <label className="row small muted">Sắp xếp
            <select className="select" style={{ width: "auto" }} value={query.sort || (query.q ? "relevance" : "popular")}
              onChange={(e) => update({ sort: e.target.value })}>
              {SORTS.filter(([k]) => k !== "relevance" || query.q).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
            </select>
          </label>
        </div>
        {data?.corrected_query && (
          <div className="notice" style={{ marginBottom: 14 }}>
            <Icon name="info" size={18} />
            <span>Không tìm thấy “{query.q}”. Đang hiển thị kết quả cho <b>“{data.corrected_query}”</b>.</span>
          </div>
        )}
        {data?.did_you_mean?.length > 0 && (
          <div className="notice warn" style={{ marginBottom: 14 }}>
            <Icon name="search" size={18} />
            <span>Có phải bạn muốn tìm: {data.did_you_mean.map((m, i) => (
              <span key={m.movie_id}>{i > 0 && ", "}<Link to={`/movies/${m.movie_id}`} style={{ color: "var(--accent)", fontWeight: 600 }}>{m.display_title}</Link></span>
            ))}?</span>
          </div>
        )}
        <ErrorNotice error={error} />
        {loading && !data ? <Spinner /> : items.length === 0 ? (
          <Empty icon="search" title="Không có phim nào khớp">Thử bỏ bớt bộ lọc hoặc dùng từ khóa khác.</Empty>
        ) : (
          <div style={{ opacity: loading ? 0.55 : 1, transition: "opacity 0.15s" }}>
            <MovieGrid movies={items} />
            {data && items.length < data.total && (
              <div className="row" style={{ justifyContent: "center", marginTop: 28 }}>
                <button className="btn ghost" onClick={loadMore}>Tải thêm ({fmtNum(data.total - items.length)} phim)</button>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
