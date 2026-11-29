import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtDate, fmtNum, fmtPct, POOL_LABELS } from "../../api.js";
import { ChartCard, DataTable, HBarChart, LineChart, Meter, StatTile } from "../../components/Charts.jsx";
import { Icon } from "../../components/Icon.jsx";
import { ErrorNotice, Spinner } from "../../ui.jsx";

const PERIODS = [[7, "7 ngày"], [30, "30 ngày"], [90, "90 ngày"]];
const SERIES = [
  ["interactions", "Tương tác trong ứng dụng / ngày"],
  ["recommendations", "Yêu cầu gợi ý / ngày"],
  ["searches", "Lượt tìm kiếm / ngày"],
  ["new_accounts", "Tài khoản mới / ngày"],
];

export default function Dashboard() {
  const [days, setDays] = useState(30);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setLoading(true);
    api("/admin/stats", { params: { days } }).then((d) => { setData(d); setError(null); }).catch(setError).finally(() => setLoading(false));
  }, [days]);

  if (error) return <ErrorNotice error={error} />;
  if (!data) return <Spinner />;
  const t = data.totals;
  const daily = data.daily.map((d) => ({ ...d, label: fmtDate(d.day).slice(0, 5) }));
  const sum = (key) => data.daily.reduce((a, d) => a + d[key], 0);
  const pools = data.engagement.map((e) => ({ ...e, label: POOL_LABELS[e.pool_type] || e.pool_type }));

  return (
    <div className="stack-lg" style={{ opacity: loading ? 0.6 : 1, transition: "opacity 0.15s" }}>
      <div className="page-head" style={{ marginBottom: 0 }}>
        <div>
          <h1>Tổng quan</h1>
          <p>Hoạt động, hiệu quả gợi ý, tìm kiếm và mức giữ chân người dùng.</p>
        </div>
      </div>
      <div className="row" role="group" aria-label="Khoảng thời gian">
        {PERIODS.map(([value, label]) => (
          <button key={value} className={days === value ? "chip on" : "chip"} onClick={() => setDays(value)}>{label}</button>
        ))}
        {data.pipeline && <span className="muted small" style={{ marginLeft: "auto" }}>
          Snapshot #{data.pipeline.pipeline_run_id} · kích hoạt {fmtDate(data.pipeline.activated_at, true)}</span>}
      </div>

      <div className="kpis">
        <StatTile label="Tài khoản" value={fmtNum(t.accounts)} hint={`${t.profiles} hồ sơ · ${t.kids_profiles} trẻ em · ${t.locked_accounts} bị khóa`} />
        <StatTile label="Tương tác 24 giờ qua" value={fmtNum(t.interactions_24h)} hint={`${fmtNum(t.app_interactions)} tương tác từ ứng dụng`} />
        <StatTile label={`Yêu cầu gợi ý (${days} ngày)`} value={fmtNum(sum("recommendations"))} hint={`${t.active_sessions} phiên đang hoạt động`} />
        <StatTile label={`Lượt tìm kiếm (${days} ngày)`} value={fmtNum(t.searches)} hint={`${data.zero_result_searches.length} từ khóa không có kết quả`} />
        <StatTile label="Đánh giá (review)" value={fmtNum(t.reviews)} hint={`${t.reported_reviews} bị báo cáo · ${t.hidden_reviews} đã ẩn`} />
        <StatTile label="Kho phim" value={fmtNum(t.movies)} hint={`${t.app_movies} thêm trong ứng dụng · ${t.hidden_movies} đang ẩn`} />
      </div>

      <div className="grid-2">
        {SERIES.map(([key, title]) => (
          <ChartCard key={key} title={title} subtitle={`Tổng ${fmtNum(sum(key))} trong ${days} ngày`}
            table={{ columns: [{ key: "day", label: "Ngày", format: (v) => fmtDate(v) }, { key, label: "Số lượng", num: true, format: fmtNum }],
              rows: data.daily }}>
            <LineChart points={daily.map((d) => ({ label: d.label, y: d[key] }))} label={title} />
          </ChartCard>
        ))}
      </div>

      <div className="grid-2">
        <ChartCard title="Tỷ lệ tương tác với gợi ý theo nguồn" subtitle="Phim được người dùng tương tác trong vòng 1 giờ sau khi được gợi ý"
          table={{ columns: [{ key: "label", label: "Nguồn" }, { key: "impressions", label: "Lượt hiển thị", num: true, format: fmtNum },
            { key: "engaged", label: "Có tương tác", num: true, format: fmtNum }, { key: "engagement_rate", label: "Tỷ lệ", num: true, format: fmtPct }],
            rows: pools }}>
          {pools.length === 0 ? <p className="muted small">Chưa có lượt gợi ý nào trong khoảng thời gian này.</p> : (
            <div className="stack" style={{ gap: 12 }}>
              {pools.map((p) => (
                <Meter key={p.pool_type} label={`${p.label} (${fmtNum(p.impressions)} lượt)`} value={p.engagement_rate} max={1}
                  display={fmtPct(p.engagement_rate)} />
              ))}
            </div>
          )}
        </ChartCard>
        <ChartCard title="Theo biến thể thuật toán" subtitle="Số yêu cầu và độ trễ phía máy chủ">
          {data.variants.length === 0 ? <p className="muted small">Chưa có dữ liệu.</p> : (
            <DataTable columns={[{ key: "variant", label: "Biến thể" }, { key: "requests", label: "Yêu cầu", num: true, format: fmtNum },
              { key: "avg_latency_ms", label: "TB (ms)", num: true }, { key: "p95_latency_ms", label: "p95 (ms)", num: true }]}
              rows={data.variants} />
          )}
        </ChartCard>
      </div>

      <div className="grid-2">
        <ChartCard title="Từ khóa được tìm nhiều nhất" subtitle={`${days} ngày gần nhất`}
          table={{ columns: [{ key: "query", label: "Từ khóa" }, { key: "searches", label: "Lượt", num: true },
            { key: "avg_results", label: "Kết quả TB", num: true }], rows: data.top_searches }}>
          {data.top_searches.length === 0 ? <p className="muted small">Chưa có lượt tìm kiếm.</p> :
            <HBarChart data={data.top_searches.map((s) => ({ label: s.query, value: s.searches, hint: `${s.avg_results} kết quả TB` }))} />}
        </ChartCard>
        <ChartCard title="Tìm kiếm không có kết quả" subtitle="Gợi ý phim nên bổ sung vào kho">
          {data.zero_result_searches.length === 0 ? <p className="muted small">Không có — mọi tìm kiếm đều trả về kết quả.</p> :
            <HBarChart data={data.zero_result_searches.map((s) => ({ label: s.query, value: s.searches }))} />}
        </ChartCard>
      </div>

      <div className="grid-2">
        <ChartCard title="Phim được tương tác nhiều nhất trong ứng dụng" subtitle={`${days} ngày gần nhất`}>
          {data.top_movies.length === 0 ? <p className="muted small">Chưa có tương tác.</p> : (
            <DataTable columns={[{ key: "display_title", label: "Phim", format: (v, r) => <Link to={`/movies/${r.movie_id}`}>{v}</Link> },
              { key: "interactions", label: "Tương tác", num: true }, { key: "ratings", label: "Rating", num: true },
              { key: "avg_rating", label: "Điểm TB", num: true }]} rows={data.top_movies} />
          )}
        </ChartCard>
        <ChartCard title="Mức giữ chân người dùng" subtitle={`Tài khoản tạo trong 60 ngày qua: ${data.retention.cohort}`}>
          {data.retention.cohort === 0 ? <p className="muted small">Chưa có tài khoản mới.</p> : (
            <div className="stack" style={{ gap: 12 }}>
              <Meter label="Quay lại sau ≥ 1 ngày" value={data.retention.d1_rate || 0} display={fmtPct(data.retention.d1_rate)} />
              <Meter label="Quay lại sau ≥ 7 ngày" value={data.retention.d7_rate || 0} display={fmtPct(data.retention.d7_rate)} />
              <p className="tiny muted">“Quay lại” = có tương tác hoặc yêu cầu gợi ý vào một ngày sau ngày đăng ký.</p>
            </div>
          )}
        </ChartCard>
      </div>

      <section className="card">
        <div className="card-title">
          <h3><Icon name="database" size={18} /> Job nền 24 giờ qua</h3>
          <Link to="/admin/engine" className="chart-toggle">Hệ thống gợi ý →</Link>
        </div>
        {data.jobs_24h.length === 0 ? <p className="muted small">Không có job nào.</p> :
          <DataTable columns={[{ key: "job_type", label: "Loại" }, { key: "status", label: "Trạng thái" }, { key: "jobs", label: "Số job", num: true }]}
            rows={data.jobs_24h} />}
      </section>
    </div>
  );
}
