import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, EVENT_LABELS, fmtDate, fmtNum, fmtPct, GROUP_LABELS, POOL_LABELS, STATUS_LABELS, STRATEGY_LABELS } from "../api.js";
import { ChartCard, DataTable, DivergingBars, HBarChart, LineChart, Meter, PointChart, StatTile } from "../components/Charts.jsx";
import { Icon } from "../components/Icon.jsx";
import { ErrorNotice, Spinner, Tabs, useToast } from "../ui.jsx";

const TABS = [["overview", "Tổng quan"], ["session", "Phiên xem"], ["taste", "Gu phim"]];
const PERIODS = [[7, "7 ngày"], [30, "30 ngày"], [90, "90 ngày"]];
const SESSION_STATUS = { ACTIVE: "Đang hoạt động", EXPIRED: "Đã hết hạn", CLOSED: "Đã đóng" };
const TRIGGER_LABELS = { OFFLINE: "pipeline Offline", BACKGROUND: "cập nhật nền", ON_DEMAND: "tạo khi cần" };
const num = (v, d = 2) => (v == null ? "—" : Number(v).toLocaleString("vi-VN", { maximumFractionDigits: d }));
const fixed = (v, d) => (v == null ? "—" : Number(v).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d }));

function StatusTag({ status }) {
  const [label, tone] = STATUS_LABELS[status] || [status, ""];
  return <span className={`tag ${tone}`}>{label}</span>;
}

/* ------------------------------------------------------------- overview */
function OverviewTab() {
  const [days, setDays] = useState(30);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    setLoading(true);
    api("/users/me/stats", { params: { days } }).then((d) => { setData(d); setError(null); }).catch(setError)
      .finally(() => setLoading(false));
  }, [days]);
  if (error) return <ErrorNotice error={error} />;
  if (!data) return <Spinner />;
  const t = data.totals;
  const s = data.sessions;
  const events = Object.entries(t.by_event).map(([k, v]) => ({ label: EVENT_LABELS[k] || k, value: v }))
    .sort((a, b) => b.value - a.value);
  const ratings = [5, 4, 3, 2, 1].map((star) => ({
    label: `${star} ★`,
    value: data.ratings.filter((r) => Math.ceil(r.rating) === star).reduce((a, r) => a + r.n, 0),
  }));
  const genres = data.genres.slice(0, 10).map((g) => ({ label: g.genre, value: g.movies,
    hint: g.avg_rating != null ? `điểm TB ${num(g.avg_rating)}★ · ${g.liked} phim thích` : `${g.liked} phim thích` }));
  const daily = data.daily.map((d) => ({ label: fmtDate(d.day).slice(0, 5), y: d.interactions }));
  const engagement = data.recommendations.engagement.map((e) => ({ ...e, label: POOL_LABELS[e.pool_type] || GROUP_LABELS[e.pool_type] || e.pool_type }));
  return (
    <div className="stack-lg" style={{ opacity: loading ? 0.6 : 1, transition: "opacity 0.15s" }}>
      <div className="row" role="group" aria-label="Khoảng thời gian">
        {PERIODS.map(([value, label]) => (
          <button key={value} className={days === value ? "chip on" : "chip"} onClick={() => setDays(value)}>{label}</button>
        ))}
        {t.first_at && <span className="muted small" style={{ marginLeft: "auto" }}>
          Hoạt động từ {fmtDate(t.first_at)} · lần gần nhất {fmtDate(t.last_at, true)}</span>}
      </div>
      <div className="kpis">
        <StatTile label="Tương tác" value={fmtNum(t.interactions)} hint={`${fmtNum(t.movies)} phim khác nhau`} />
        <StatTile label="Phim đã chấm điểm" value={fmtNum(t.rated_movies)}
          hint={t.mean_rating != null ? `điểm trung bình ${num(t.mean_rating)}★` : "chưa chấm phim nào"} />
        <StatTile label="Phiên xem" value={fmtNum(s.sessions)}
          hint={s.sessions ? `TB ${num(s.avg_interactions, 1)} tương tác · ${num(s.avg_minutes, 1)} phút` : "chưa có phiên"} />
        <StatTile label={`Lượt gợi ý (${days} ngày)`} value={fmtNum(data.recommendations.requests)}
          hint={`${fmtNum(data.recommendations.distinct_movies)} phim khác nhau được gợi ý`} />
        <StatTile label="Yêu thích · Xem sau" value={`${fmtNum(data.library.favorites)} · ${fmtNum(data.library.watchlist)}`}
          hint={`${data.library.collections} bộ sưu tập · ${data.library.reviews} review`} />
      </div>
      <div className="grid-2">
        <ChartCard title="Hoạt động theo ngày" subtitle={`Số tương tác mỗi ngày, ${days} ngày gần nhất`}
          table={{ columns: [{ key: "day", label: "Ngày", format: (v) => fmtDate(v) }, { key: "interactions", label: "Tương tác", num: true },
            { key: "ratings", label: "Chấm điểm", num: true }], rows: data.daily }}>
          <LineChart points={daily} label="Số tương tác mỗi ngày" />
        </ChartCard>
        <ChartCard title="Điểm bạn đã chấm" subtitle={`${fmtNum(t.rated_movies)} phim (lần chấm gần nhất của mỗi phim)`}
          table={{ columns: [{ key: "label", label: "Mức điểm" }, { key: "value", label: "Số phim", num: true }], rows: ratings }}>
          {t.rated_movies ? <HBarChart data={ratings} /> : <p className="muted small">Bạn chưa chấm điểm phim nào.</p>}
        </ChartCard>
      </div>
      <div className="grid-2">
        <ChartCard title="Thể loại bạn xem nhiều nhất" subtitle="Số phim đã tương tác theo thể loại (một phim có thể thuộc nhiều thể loại)"
          table={{ columns: [{ key: "genre", label: "Thể loại" }, { key: "movies", label: "Phim", num: true },
            { key: "rated", label: "Đã chấm", num: true }, { key: "avg_rating", label: "Điểm TB", num: true, format: (v) => num(v) },
            { key: "liked", label: "Thích", num: true }], rows: data.genres }}>
          {genres.length ? <HBarChart data={genres} /> : <p className="muted small">Chưa có dữ liệu.</p>}
        </ChartCard>
        <ChartCard title="Bạn tương tác với phim được gợi ý" subtitle="Tỷ lệ phim được gợi ý mà bạn mở, chấm điểm hoặc lưu trong vòng 1 giờ, theo nguồn"
          table={{ columns: [{ key: "label", label: "Nguồn" }, { key: "impressions", label: "Lượt hiển thị", num: true },
            { key: "engaged", label: "Có tương tác", num: true }, { key: "engagement_rate", label: "Tỷ lệ", num: true, format: fmtPct }],
            rows: engagement }}>
          {engagement.length === 0 ? <p className="muted small">Chưa có lượt gợi ý nào trong khoảng thời gian này.</p> : (
            <div className="stack" style={{ gap: 12 }}>
              {engagement.map((e) => (
                <Meter stacked key={e.pool_type} label={`${e.label} (${fmtNum(e.impressions)} lượt hiển thị)`} value={e.engagement_rate}
                  display={fmtPct(e.engagement_rate)} />
              ))}
            </div>
          )}
        </ChartCard>
      </div>
      <div className="grid-2">
        <ChartCard title="Loại tương tác" subtitle="Toàn bộ lịch sử"
          table={{ columns: [{ key: "label", label: "Loại" }, { key: "value", label: "Số lần", num: true }], rows: events }}>
          {events.length ? <HBarChart data={events} /> : <p className="muted small">Chưa có tương tác.</p>}
        </ChartCard>
        <section className="card">
          <h3 style={{ marginBottom: 10 }}>Phim bạn chấm cao nhất</h3>
          {data.top_rated.length === 0 ? <p className="muted small">Chưa có.</p> : (
            <div className="stack" style={{ gap: 8 }}>
              {data.top_rated.map((m) => (
                <div key={m.movie_id} className="row between small">
                  <Link to={`/movies/${m.movie_id}`} style={{ fontWeight: 600 }}>{m.display_title}{m.release_year ? ` (${m.release_year})` : ""}</Link>
                  <span className="rating"><Icon name="star" size={13} filled /> {num(m.rating, 1)}</span>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
      <section className="card">
        <h3 style={{ marginBottom: 10 }}>Các phiên xem gần đây</h3>
        {data.recent_sessions.length === 0 ? <p className="muted small">Chưa có phiên xem nào.</p> : (
          <DataTable columns={[{ key: "session_id", label: "#" }, { key: "started_at", label: "Bắt đầu", format: (v) => fmtDate(v, true) },
            { key: "minutes", label: "Thời lượng (phút)", num: true, format: (v) => num(v, 1) },
            { key: "interaction_count", label: "Tương tác", num: true }, { key: "positive_count", label: "Tích cực", num: true },
            { key: "refresh_count", label: "Cập nhật khám phá", num: true },
            { key: "status", label: "Trạng thái", format: (v) => SESSION_STATUS[v] || v }]} rows={data.recent_sessions} />
        )}
      </section>
    </div>
  );
}

/* -------------------------------------------------------------- session */
function weightCurve(p, current) {
  const top = Math.max(12, Math.min(40, current + 6));
  const step = top > 24 ? 2 : 1;
  const ns = [];
  for (let n = 0; n <= top; n += step) ns.push(n);
  if (!ns.includes(current)) ns.push(current);
  ns.sort((a, b) => a - b);
  const alpha = ns.map((n) => (n === 0 ? 1 : Math.max(1 / (1 + p.rho * n), p.alpha_floor)));
  return { ns, alpha, beta: alpha.map((a) => 1 - a) };
}

function SessionTab() {
  const toast = useToast();
  const [session, setSession] = useState(undefined);
  const load = useCallback(() => api("/sessions/current").then(setSession).catch(() => setSession(null)), []);
  useEffect(() => { load(); }, [load]);
  const close = async () => {
    await api("/sessions/current/close", { method: "POST" });
    toast("Đã kết thúc phiên — phiên mới sẽ bắt đầu ở lần tương tác kế tiếp", "good");
    load();
  };
  const curve = useMemo(() => (session ? weightCurve(session.parameters, session.interaction_count) : null), [session]);
  if (session === undefined) return <Spinner />;
  if (!session) return <section className="card"><p className="muted">Chưa có phiên xem nào — hãy chấm điểm hoặc mở vài phim.</p></section>;
  const p = session.parameters;
  const w = session.weights;
  const interests = session.genre_interests.map((g) => ({ label: g.genre, value: g.interest, n: g.interactions }));
  const groups = Object.entries(session.exploration_groups || {}).map(([k, v]) => ({ label: GROUP_LABELS[k] || k, value: v }))
    .sort((a, b) => b.value - a.value);
  const gen = session.generation;
  const lt = session.long_term;
  const cold = gen?.strategy === "COLD_START";
  const r = session.refresh;
  const currentIndex = curve.ns.indexOf(session.interaction_count);
  const paramRows = [
    { name: "ρ", value: p.rho, meaning: "Tốc độ chuyển trọng số từ sở thích dài hạn sang phiên: α_t = max(1 / (1 + ρ·n_t), α_min)" },
    { name: "α_min", value: p.alpha_floor, meaning: "Trọng số tối thiểu của sở thích dài hạn khi phiên kéo dài" },
    { name: "γ", value: p.gamma, meaning: "Trọng số của điểm khám phá S_E" },
    { name: "Suất khám phá", value: p.exploration_slots, meaning: `Số phim khám phá tối thiểu trong Top-${p.top_n}` },
    { name: "β (EMA)", value: p.ema_beta, meaning: "Độ “nhớ” của mức quan tâm theo thể loại: S_t = β·S_{t−1} + (1 − β)·E" },
    { name: "η", value: p.eta_long_term, meaning: "Tỷ trọng sở thích dài hạn khi tính mức liên quan của thể loại" },
    { name: "Chu kỳ bán rã", value: `${num(p.decay_half_life_minutes, 0)} phút`, meaning: "Ảnh hưởng của một tương tác giảm một nửa sau khoảng thời gian này" },
    { name: "Hết phiên sau", value: `${num(p.timeout_minutes, 0)} phút`, meaning: "Khoảng nghỉ không tương tác để mở phiên mới" },
  ];
  return (
    <div className="stack-lg">
      <section className="card">
        <div className="card-title">
          <h3><Icon name="clock" size={18} /> Phiên #{session.session_id}</h3>
          {session.status === "ACTIVE" && <button className="btn sm ghost" onClick={close}>Kết thúc phiên</button>}
        </div>
        <div className="kpis">
          <StatTile label="Trạng thái" value={<span style={{ fontSize: "1.1rem" }}>{SESSION_STATUS[session.status] || session.status}</span>}
            hint={`Bắt đầu ${fmtDate(session.started_at, true)}`} />
          <StatTile label="Tương tác trong phiên (n_t)" value={session.interaction_count} hint={`${session.positive_count} tích cực mạnh`} />
          <StatTile label="Cập nhật Exploration Pool" value={session.refresh_count} hint={`${session.session_added_candidates} phim thêm trong phiên`} />
          <StatTile label="Trọng số α_t · β_t" value={<span style={{ fontSize: "1.25rem", whiteSpace: "nowrap" }}>{num(w.alpha)} · {num(w.beta)}</span>}
            hint={`dài hạn · phiên; khám phá γ = ${num(w.gamma)}`} />
          <StatTile label="Chiến lược" value={<span style={{ fontSize: "1.05rem" }}>{STRATEGY_LABELS[gen?.strategy] || "—"}</span>}
            hint={gen ? `generation #${gen.generation_id} · ${TRIGGER_LABELS[gen.trigger_type] || gen.trigger_type}` : ""} />
        </div>
      </section>
      <div className="grid-2">
        <ChartCard title="Trọng số theo số tương tác trong phiên" subtitle={`α_t = max(1 / (1 + ${num(p.rho)}·n_t); ${num(p.alpha_floor)}), β_t = 1 − α_t; điểm đánh dấu là phiên hiện tại`}
          table={{ columns: [{ key: "n", label: "n_t", num: true }, { key: "alpha", label: "α_t", num: true, format: (v) => num(v, 3) },
            { key: "beta", label: "β_t", num: true, format: (v) => num(v, 3) }],
            rows: curve.ns.map((n, i) => ({ n, alpha: curve.alpha[i], beta: curve.beta[i] })) }}>
          <PointChart labels={curve.ns.map(String)} label="Trọng số alpha và beta theo số tương tác"
            series={[{ key: "alpha", label: "α_t — sở thích dài hạn", values: curve.alpha, color: "--series-1" },
              { key: "beta", label: "β_t — phiên hiện tại", values: curve.beta, color: "--series-2" }]}
            markers={{ current: currentIndex }} format={(v) => num(v, 3)} axisFormat={(v) => num(v, 2)} includeZero xTitle="n_t (số tương tác trong phiên)" />
        </ChartCard>
        <ChartCard title="Mức quan tâm theo thể loại trong phiên" subtitle={`EMA: S_t = ${num(p.ema_beta)}·S_{t−1} + ${num(1 - p.ema_beta)}·tín hiệu, từ −1 đến 1`}
          table={{ columns: [{ key: "label", label: "Thể loại" }, { key: "value", label: "Mức quan tâm", num: true, format: (v) => fixed(v, 3) },
            { key: "n", label: "Tương tác", num: true }], rows: interests }}>
          {interests.length ? <DivergingBars data={interests} /> : <p className="muted small">Chưa có tương tác trong phiên này.</p>}
        </ChartCard>
      </div>
      <div className="grid-3">
        <ChartCard title="Exploration Pool của phiên" subtitle={`${session.exploration_pool_size} phim dùng cho khám phá, theo nhóm`}
          table={{ columns: [{ key: "label", label: "Nhóm" }, { key: "value", label: "Số phim", num: true }], rows: groups }}>
          {groups.length ? <HBarChart data={groups} format={(v) => v} /> : <p className="muted small">Trống.</p>}
        </ChartCard>
        <section className="card stack">
          <h3>Điều kiện cập nhật Exploration Pool</h3>
          <Meter stacked label={`Tín hiệu tích cực từ lần cập nhật trước (cần ${r.min_positive})`} value={r.positives_since_refresh}
            max={r.min_positive} display={`${r.positives_since_refresh}/${r.min_positive}`} />
          <Meter stacked label={`Thay đổi trạng thái max|S_t − S_ref| (cần ${num(r.min_change)})`} value={r.max_change}
            max={r.min_change} display={num(r.max_change, 3)} />
          <p className="small text-2">{r.would_trigger ? "Cả hai điều kiện đã thỏa — pool sẽ được cập nhật ở tương tác kế tiếp." :
            "Pool của phiên được cập nhật khi cả hai điều kiện thỏa (và có phim thay thế đạt cổng chất lượng)."}</p>
        </section>
        <section className="card stack">
          <h3>Cập nhật hồ sơ dài hạn (nền)</h3>
          {cold ? (
            <Meter stacked label={`Rating để cá nhân hóa (cần ${lt.fold_in_min_ratings})`} value={lt.ratings} max={lt.fold_in_min_ratings}
              display={`${lt.ratings}/${lt.fold_in_min_ratings}`} />
          ) : (
            <Meter stacked label={`Tương tác mới kể từ lần sinh ứng viên gần nhất (cần ${lt.refresh_every})`} value={lt.since_generation}
              max={lt.refresh_every} display={`${lt.since_generation}/${lt.refresh_every}`} />
          )}
          <p className="small text-2">
            {lt.visible_interactions} tương tác được dùng cho hồ sơ dài hạn ({lt.ratings} rating).
            {gen && ` Tập ứng viên hiện tại: ${fmtNum(gen.preference_count)} phim theo sở thích + ${fmtNum(gen.exploration_count)} phim khám phá, tạo ${fmtDate(gen.created_at, true)}.`}
          </p>
        </section>
      </div>
      <section className="card">
        <h3 style={{ marginBottom: 10 }}>Tham số đang áp dụng</h3>
        <DataTable columns={[{ key: "name", label: "Tham số" }, { key: "value", label: "Giá trị", num: true, format: (v) => (typeof v === "number" ? num(v, 3) : v) },
          { key: "meaning", label: "Ý nghĩa" }]} rows={paramRows} />
        <p className="tiny muted" style={{ marginTop: 8 }}>Mỗi giá trị được chọn bằng thực nghiệm; xem tài liệu hệ thống để biết bằng chứng.</p>
      </section>
      {session.events.length > 0 && (
        <section className="card">
          <h3 style={{ marginBottom: 10 }}>Tương tác trong phiên</h3>
          <DataTable columns={[{ key: "title", label: "Phim", format: (v, row) => <Link to={`/movies/${row.movie_id}`} style={{ fontWeight: 600 }}>{v}</Link> },
            { key: "genres", label: "Thể loại" }, { key: "signal", label: "Tín hiệu E", num: true, format: (v) => `${v > 0 ? "+" : ""}${v}` },
            { key: "occurred_at", label: "Thời điểm", format: (v) => fmtDate(v, true) }]}
            rows={[...session.events].reverse().map((e) => ({ movie_id: e.movie.movie_id, title: e.movie.display_title || e.movie.title,
              genres: e.movie.genres.join(", "), signal: e.signal, occurred_at: e.occurred_at }))} />
        </section>
      )}
    </div>
  );
}

/* ---------------------------------------------------------------- taste */
function GenrePreferences() {
  const toast = useToast();
  const [genres, setGenres] = useState([]);
  const [selected, setSelected] = useState([]);
  useEffect(() => {
    api("/genres").then(setGenres).catch(() => {});
    api("/users/me/genre-preferences").then((d) => setSelected(d.genre_ids)).catch(() => {});
  }, []);
  const toggle = (id) => setSelected((s) => (s.includes(id) ? s.filter((g) => g !== id) : [...s, id]));
  const save = async () => {
    const r = await api("/users/me/genre-preferences", { method: "PUT", body: { genre_ids: selected } });
    toast(r.regenerated ? "Đã lưu — danh sách khởi đầu đã được tạo lại" : "Đã lưu thể loại yêu thích", "good");
  };
  return (
    <section className="card">
      <div className="card-title"><h3><Icon name="heart" size={18} /> Thể loại bạn yêu thích</h3></div>
      <p className="small muted" style={{ marginBottom: 12 }}>
        Dùng như vài lượt “thích” ban đầu cho mỗi thể loại. Thể loại không chọn <b>không</b> bị coi là không thích.
      </p>
      <div className="chips">
        {genres.map((g) => (
          <button key={g.genre_id} className={selected.includes(g.genre_id) ? "chip on" : "chip"} onClick={() => toggle(g.genre_id)}>{g.name}</button>
        ))}
      </div>
      <div className="row" style={{ marginTop: 14 }}><button className="btn primary" onClick={save}>Lưu lựa chọn</button></div>
    </section>
  );
}

function TasteTab() {
  const [profile, setProfile] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api("/users/me/profile").then(setProfile).catch(setError); }, []);
  const rows = (profile?.genres || []).map((g) => ({ label: g.genre, value: g.preference_score, status: g.status, n: g.interaction_count,
    confidence: g.confidence }));
  const counts = rows.reduce((acc, r) => ({ ...acc, [r.status]: (acc[r.status] || 0) + 1 }), {});
  return (
    <div className="stack-lg">
      <ErrorNotice error={error} />
      <div className="kpis">
        {["INTERESTED", "WEAK_INTEREST", "DISINTERESTED", "UNKNOWN"].map((s) => (
          <StatTile key={s} label={STATUS_LABELS[s][0]} value={counts[s] || 0} hint="thể loại" />
        ))}
      </div>
      <div className="layout-main-side">
        <ChartCard title="Sở thích dài hạn theo thể loại" subtitle="Điểm P̃ đã làm mượt Bayesian: −1 không thích → +1 rất thích; thể loại ít dữ liệu được kéo về mức chung"
          table={{ columns: [{ key: "label", label: "Thể loại" }, { key: "value", label: "Điểm", num: true, format: (v) => fixed(v, 3) },
            { key: "n", label: "Tương tác", num: true }, { key: "confidence", label: "Độ tin cậy", num: true, format: (v) => fixed(v, 2) },
            { key: "status", label: "Trạng thái", format: (v) => (STATUS_LABELS[v] || [v])[0] }], rows }}>
          {!profile ? <Spinner /> : <DivergingBars data={rows} extra={(d) => <StatusTag status={d.status} />} />}
        </ChartCard>
        <GenrePreferences />
      </div>
    </div>
  );
}

export default function StatsPage() {
  const { tab = "overview" } = useParams();
  const navigate = useNavigate();
  const active = TABS.some(([k]) => k === tab) ? tab : "overview";
  return (
    <div className="stack-lg">
      <div className="page-head" style={{ marginBottom: 0 }}>
        <div>
          <h1><Icon name="chart" size={26} /> Thống kê của tôi</h1>
          <p>Hoạt động của bạn, phiên xem hiện tại và hồ sơ sở thích mà hệ thống dùng để gợi ý. Các thông số này chỉ hiển thị ở đây.</p>
        </div>
      </div>
      <Tabs tabs={TABS} value={active} onChange={(key) => navigate(`/stats/${key}`)} />
      {active === "overview" && <OverviewTab />}
      {active === "session" && <SessionTab />}
      {active === "taste" && <TasteTab />}
    </div>
  );
}
