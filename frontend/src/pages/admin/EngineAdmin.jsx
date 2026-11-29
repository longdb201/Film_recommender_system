import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtDate, fmtNum } from "../../api.js";
import { DataTable } from "../../components/Charts.jsx";
import { Icon } from "../../components/Icon.jsx";
import { Modal, useToast } from "../../ui.jsx";

const SCENARIOS = {
  BULK_INTERACTIONS: { count: 2000, label: "1 · Ghi hàng loạt tương tác" },
  NEW_USER: { count: 20, label: "2 · Người dùng mới" },
  EXISTING_USER_ADD_INTERACTION: { count: 1, label: "3 · Người dùng cũ thêm tương tác" },
  NEW_MOVIE: { count: 5, label: "4 · Thêm phim mới" },
};
const METRICS = [["recall_at_10", "Recall@10"], ["ndcg_at_10", "NDCG@10"], ["candidate_recall", "Candidate recall"],
  ["intra_list_diversity", "Đa dạng (ILD)"], ["novelty", "Mới lạ"], ["catalog_coverage", "Độ phủ"], ["personalization", "Cá nhân hóa"]];
const STATUS_TONE = { COMPLETED: "good", FAILED: "bad", RUNNING: "accent", PENDING: "" };

export default function EngineAdmin() {
  const toast = useToast();
  const [pipeline, setPipeline] = useState(null);
  const [jobs, setJobs] = useState([]);
  const [sims, setSims] = useState([]);
  const [evals, setEvals] = useState([]);
  const [scenario, setScenario] = useState("EXISTING_USER_ADD_INTERACTION");
  const [count, setCount] = useState(1);
  const [selected, setSelected] = useState(null);

  const load = useCallback(async () => {
    const [p, j, s, e] = await Promise.all([
      api("/pipelines/active").catch(() => null),
      api("/jobs", { params: { limit: 12 } }).catch(() => []),
      api("/simulations", { params: { limit: 12 } }).catch(() => []),
      api("/models/runs", { params: { model_name: "evaluation", limit: 5 } }).catch(() => []),
    ]);
    setPipeline(p); setJobs(j); setSims(s); setEvals(e);
  }, []);
  useEffect(() => {
    load();
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, [load]);

  const runPipeline = async () => {
    if (!window.confirm("Chạy lại toàn bộ pipeline Offline (huấn luyện SVD, sinh lại hai pool) mất khoảng 4–5 phút. Tiếp tục?")) return;
    try { await api("/pipelines", { method: "POST", body: { include_online: true, activate: true } }); toast("Đã xếp job RUN_PIPELINE", "good"); load(); }
    catch (err) { toast(err.message, "error"); }
  };
  const runEvaluation = async () => {
    try { await api("/models/evaluations", { method: "POST", body: { max_users: 500 } }); toast("Đã xếp job đánh giá (500 người dùng)", "good"); load(); }
    catch (err) { toast(err.message, "error"); }
  };
  const runSimulation = async () => {
    try {
      const run = await api("/simulations", { method: "POST", body: { scenario_type: scenario, requested_count: Number(count) } });
      await api(`/simulations/${run.simulation_run_id}/start`, { method: "POST" });
      toast(`Đã xếp mô phỏng #${run.simulation_run_id}`, "good");
      load();
    } catch (err) { toast(err.message, "error"); }
  };

  const latest = evals[0]?.metrics?.metrics;
  const stats = pipeline?.stats || {};
  return (
    <div className="stack-lg">
      <div className="page-head" style={{ marginBottom: 0 }}>
        <div><h1>Hệ thống gợi ý</h1><p>Snapshot Offline, đánh giá M1–M4, mô phỏng và job nền. Trang tự làm mới mỗi 5 giây.</p></div>
      </div>
      <div className="grid-2">
        <section className="card stack">
          <h3><Icon name="database" size={18} /> Snapshot đang hoạt động</h3>
          {pipeline ? (
            <div className="kpis" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))" }}>
              <div><div className="muted small">Pipeline / model run</div><b>#{pipeline.pipeline_run_id} / #{pipeline.model_run_id}</b></div>
              <div><div className="muted small">Kích hoạt</div><b>{fmtDate(pipeline.activated_at, true)}</b></div>
              <div><div className="muted small">Người dùng × phim</div><b>{fmtNum(stats.n_users)} × {fmtNum(stats.n_movies)}</b></div>
              <div><div className="muted small">Tương tác hiển thị</div><b>{fmtNum(stats.n_visible_interactions)}</b></div>
              <div><div className="muted small">Ứng viên / người dùng</div>
                <b>{Math.round(stats.candidates?.avg_preference || 0)} + {Math.round(stats.candidates?.avg_exploration || 0)}</b></div>
              <div><div className="muted small">Thời gian chạy</div><b>{stats.duration_seconds} giây</b></div>
            </div>
          ) : <p className="muted">Chưa có snapshot hoạt động.</p>}
          <div className="row">
            <button className="btn primary" onClick={runPipeline}><Icon name="refresh" size={16} /> Chạy pipeline Offline</button>
            <button className="btn ghost" onClick={runEvaluation}><Icon name="chart" size={16} /> Đánh giá M1–M4</button>
          </div>
        </section>
        <section className="card stack">
          <h3><Icon name="play" size={18} /> Mô phỏng</h3>
          <div className="row">
            <select className="select" style={{ flex: 1, minWidth: 220 }} value={scenario}
              onChange={(e) => { setScenario(e.target.value); setCount(SCENARIOS[e.target.value].count); }}>
              {Object.entries(SCENARIOS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
            </select>
            <input className="input" type="number" min={1} value={count} onChange={(e) => setCount(e.target.value)} style={{ width: 100 }} />
            <button className="btn primary" onClick={runSimulation}>Chạy</button>
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>#</th><th>Kịch bản</th><th>Trạng thái</th><th className="num">Đã ghi</th></tr></thead>
              <tbody>
                {sims.map((s) => (
                  <tr key={s.simulation_run_id} onClick={() => setSelected(s)} style={{ cursor: "pointer" }}>
                    <td>{s.simulation_run_id}</td><td>{SCENARIOS[s.scenario_type]?.label || s.scenario_type}</td>
                    <td><span className={`tag ${STATUS_TONE[s.status]}`}>{s.status}</span></td><td className="num">{s.inserted_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {latest && (
        <section className="card">
          <div className="card-title">
            <h3>Đánh giá gần nhất (model run #{evals[0].model_run_id})</h3>
            <span className="muted small">{evals[0].metrics.protocol.users} người dùng TEST + {evals[0].metrics.protocol.new_users} người dùng mới ·{" "}
              <Link to="/admin/experiments" className="chart-toggle">Bằng chứng cho từng tham số →</Link></span>
          </div>
          <DataTable columns={[{ key: "variant", label: "Biến thể" },
            ...METRICS.map(([k, label]) => ({ key: k, label, num: true, format: (v) => (v == null ? "—" : v.toFixed(4)) }))]}
            rows={["M1", "M2", "M3", "M4"].map((v) => ({ variant: v, ...(latest[v] || {}) }))} />
        </section>
      )}

      <section className="card">
        <h3 style={{ marginBottom: 10 }}>Job nền gần đây</h3>
        <DataTable columns={[{ key: "job_id", label: "#" }, { key: "job_type", label: "Loại" },
          { key: "status", label: "Trạng thái", format: (v) => <span className={`tag ${STATUS_TONE[v]}`}>{v}</span> },
          { key: "attempts", label: "Lần thử", num: true }, { key: "created_at", label: "Tạo lúc", format: (v) => fmtDate(v, true) }]} rows={jobs} />
      </section>

      {selected && (
        <Modal title={`Kết quả mô phỏng #${selected.simulation_run_id}`} onClose={() => setSelected(null)}>
          <pre className="json">{JSON.stringify(selected.status === "FAILED" ? selected.error_message : selected.result, null, 2)}</pre>
        </Modal>
      )}
    </div>
  );
}
