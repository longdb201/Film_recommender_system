import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api, fmtDate, fmtNum } from "../../api.js";
import { ChartCard, ColumnChart, DataTable, HBarChart, PointChart, StatTile } from "../../components/Charts.jsx";
import { Icon } from "../../components/Icon.jsx";
import { Empty, ErrorNotice, Spinner } from "../../ui.jsx";

/* ------------------------------------------------------------ formatting */
/** vi-VN number; a non-zero value that would round to 0 keeps its first significant digit, and "-0" never appears. */
function num(v, d = 4) {
  if (v == null || Number.isNaN(Number(v))) return "—";
  const x = Number(v);
  if (x === 0) return "0";
  let digits = d;
  while (digits < 6 && Math.abs(x) < 0.5 * 10 ** -digits) digits += 1;
  const r = Math.abs(x) < 0.5 * 10 ** -digits ? 0 : x;
  return r.toLocaleString("vi-VN", { maximumFractionDigits: digits });
}
const pct = (v, d = 1) => (v == null ? "—" : `${v > 0 ? "+" : ""}${num(v, d)}%`);
const signed = (v, d = 4) => (v == null ? "—" : `${v > 0 ? "+" : ""}${num(v, d)}`);
const ci = (x, d = 4) => (x ? `${signed(x.mean, d)} (KTC 95% ${signed(x.low, d)} … ${signed(x.high, d)})` : "—");
const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
/** A configuration value: booleans in words, tiny numbers as powers of ten (ε = 10⁻⁶, never "0"). */
function value(v) {
  if (typeof v === "boolean") return v ? "có" : "không";
  if (typeof v === "number" && v !== 0 && Math.abs(v) < 1e-3) {
    const [mantissa, exp] = v.toExponential().split("e");
    const power = `10${String(Number(exp)).split("").map((c) => SUP[c]).join("")}`;
    return Number(mantissa) === 1 ? power : `${num(Number(mantissa), 2)}·${power}`;
  }
  return num(v);
}
const POPULATION = {
  known: "Người dùng có lịch sử · VALIDATION",
  cold: "Người dùng mới mô phỏng",
  items: "Thế giới có 200 phim mới mô phỏng",
};
/** Fractional bin index of value v for bins delimited by ascending edges (for reference lines). */
function binPos(edges, v) {
  for (let i = 0; i < edges.length - 1; i += 1) {
    const lo = edges[i];
    const hi = edges[i + 1];
    if (v >= lo && v <= hi) return i + (Number.isFinite(hi) && hi > lo ? (v - lo) / (hi - lo) : 0);
  }
  return edges.length - 1;
}

const GROUPS = ["Xếp hạng", "Phiên", "Tín hiệu", "Hồ sơ", "Pool", "Chất lượng", "Tương đồng", "Collaborative Filtering",
  "Người dùng mới", "Phim mới", "Nền", "Vận hành & phương pháp"];

/* -------------------------------------------- every parameter -> evidence */
const P = (key, group, label, evidence, extra = {}) => ({ key, group, label, evidence, ...extra });
const PARAMS = [
  P("ranking.rho", "Xếp hạng", "ρ — tốc độ chuyển trọng số sang phiên", ["sweep:ranking.rho", "sweep:ranking.rho_x_alpha_floor"]),
  P("ranking.alpha_floor", "Xếp hạng", "α_min — sàn của trọng số dài hạn", ["sweep:ranking.alpha_floor", "sweep:ranking.rho_x_alpha_floor"]),
  P("ranking.gamma", "Xếp hạng", "γ — trọng số khám phá", ["sweep:ranking.gamma"]),
  P("ranking.exploration_slots", "Xếp hạng", "Suất khám phá bảo đảm", ["sweep:ranking.exploration_slots"]),
  P("ranking.epsilon", "Xếp hạng", "ε — ổn định số học của S_S", ["sweep:ranking.epsilon"]),
  P("ranking.top_n", "Xếp hạng", "Top-N", [], { kind: "PRODUCT", note: "Quyết định sản phẩm: một hàng 10 phim; mọi chỉ số tính @10 (quy ước của giao thức Top-N, Cremonesi và cộng sự 2010)." }),
  P("session.timeout_minutes", "Phiên", "Thời gian chờ hết phiên", ["sweep:session.timeout_minutes", "analysis:session_gaps"]),
  P("session.ema_beta", "Phiên", "β — hệ số EMA", ["sweep:session.ema_beta"]),
  P("session.eta_long_term", "Phiên", "η — tỷ trọng dài hạn trong TopicScore", ["sweep:session.eta_long_term"]),
  P("session.refresh_min_positive", "Phiên", "Tín hiệu tích cực tối thiểu để cập nhật pool", ["sweep:session.refresh_min_positive"]),
  P("session.refresh_min_change", "Phiên", "Thay đổi trạng thái tối thiểu", ["sweep:session.refresh_min_change"]),
  P("session.max_replacements", "Phiên", "Số phim thay tối đa", ["sweep:session.max_replacements"]),
  P("session.hot_genres", "Phiên", "Số thể loại nóng", ["sweep:session.hot_genres"]),
  P("session.protected_group_floor", "Phiên", "Sàn giữ nhóm Unexplored/Distant", ["sweep:session.protected_group_floor"]),
  P("session.decay_half_life_minutes", "Phiên", "Chu kỳ bán rã của S_S", ["sweep:session.decay_half_life_minutes", "analysis:context_dt"]),
  P("session.max_future_skew_minutes", "Vận hành & phương pháp", "Lệch giờ tương lai tối đa", [], { kind: "OPERATIONAL", note: "Kiểm tra dữ liệu vào (đồng hồ máy khách lệch); không tham gia tính điểm nên không có thực nghiệm chất lượng." }),
  P("signals.positive_threshold", "Tín hiệu", "Ngưỡng E = +1", ["sweep:signals.positive_threshold"]),
  P("signals.negative_threshold", "Tín hiệu", "Ngưỡng E = −1", ["sweep:signals.negative_threshold"]),
  P("signals.like_signal", "Tín hiệu", "f(LIKE)", ["sweep:signals.like_dislike", "analysis:signals"]),
  P("signals.dislike_signal", "Tín hiệu", "f(DISLIKE)", ["sweep:signals.like_dislike", "analysis:signals"]),
  P("signals.view_long_term", "Tín hiệu", "f(VIEW)", ["sweep:signals.view_long_term", "analysis:signals"]),
  P("signals.view_session", "Tín hiệu", "E(VIEW)", ["sweep:signals.view_session", "analysis:signals"]),
  P("signals.click_long_term", "Tín hiệu", "f(CLICK)", ["analysis:signals"], { kind: "LIMIT", note: "MovieLens không có sự kiện CLICK. Cận trên là giá trị tối ưu của VIEW (mô phỏng); CLICK (chưa xem) mang ít thông tin hơn nên đặt thấp hơn VIEW. Cần hiệu chỉnh bằng nhật ký Online." }),
  P("signals.click_session", "Tín hiệu", "E(CLICK)", ["analysis:signals"], { kind: "LIMIT", note: "Như f(CLICK): bị chặn trên bởi E(VIEW); cần dữ liệu click thật để ước lượng." }),
  P("profile.smoothing_k", "Hồ sơ", "k — Bayesian smoothing", ["sweep:profile.smoothing_k"]),
  P("profile.min_known_interactions", "Hồ sơ", "Tương tác tối thiểu (UNKNOWN)", ["sweep:profile.min_known_interactions"]),
  P("profile.interested_threshold", "Hồ sơ", "Ngưỡng INTERESTED", ["sweep:profile.interested_threshold", "analysis:profiles"]),
  P("profile.disinterested_threshold", "Hồ sơ", "Ngưỡng DISINTERESTED", ["sweep:profile.disinterested_threshold", "analysis:profiles"]),
  P("profile.onboarding_pseudo_count", "Người dùng mới", "Quan sát giả cho thể loại onboarding", ["sweep:profile.onboarding_pseudo_count"]),
  P("quality.bayes_m", "Chất lượng", "m — độ co Bayesian", ["sweep:quality.bayes_m", "analysis:quality"]),
  P("quality.min_ratings_eligible", "Chất lượng", "Số rating tối thiểu (cổng)", ["sweep:quality.min_ratings_eligible", "analysis:quality"]),
  P("quality.min_quality_eligible", "Chất lượng", "Q tối thiểu (cổng)", ["sweep:quality.min_quality_eligible", "analysis:quality"]),
  P("cf.factors", "Collaborative Filtering", "k — số nhân tố", ["mf:grid"]),
  P("cf.reg", "Collaborative Filtering", "λ — weighted-λ", ["mf:grid"]),
  P("cf.bias_reg_user", "Collaborative Filtering", "λ_bu", ["mf:bias_reg_user"]),
  P("cf.bias_reg_item", "Collaborative Filtering", "λ_bi", ["mf:bias_reg_item"]),
  P("cf.init_std", "Collaborative Filtering", "Độ lệch chuẩn khởi tạo", ["mf:init_std"]),
  P("cf.seed", "Collaborative Filtering", "Seed khởi tạo", ["mf:seed"]),
  P("cf.iterations", "Collaborative Filtering", "Số vòng ALS tối đa", ["mf:iterations"]),
  P("cf.early_stopping", "Collaborative Filtering", "Dừng sớm trên VALIDATION", ["mf:iterations"]),
  P("cf.refit_on_validation", "Collaborative Filtering", "Huấn luyện lại trên TRAIN + VALIDATION", ["mf:refit"]),
  P("cf.min_item_ratings", "Collaborative Filtering", "Rating tối thiểu của phim trong Preference Pool", ["sweep:cf.min_item_ratings"]),
  P("similarity.top_k", "Tương đồng", "Số láng giềng", ["sweep:similarity.top_k"]),
  P("similarity.shrinkage", "Tương đồng", "Shrinkage ITEM_CF", ["sweep:similarity.shrinkage"]),
  P("similarity.min_common", "Tương đồng", "Người dùng chung tối thiểu", ["sweep:similarity.min_common"]),
  P("similarity.content_year_scale", "Phim mới", "Thang năm CONTENT", ["sweep:similarity.content_year_scale"]),
  P("similarity.content_weight", "Phim mới", "Trọng số cạnh CONTENT", ["sweep:similarity.content_weight"]),
  P("pools.preference_size", "Pool", "Kích thước Preference Pool", ["sweep:pools.preference_size"]),
  P("pools.exploration_size", "Pool", "Kích thước Exploration Pool", ["sweep:pools.exploration_size"]),
  P("pools.unexplored_ratio", "Pool", "Tỷ lệ Unexplored", ["sweep:pools.group_ratios"]),
  P("pools.adjacent_ratio", "Pool", "Tỷ lệ Adjacent", ["sweep:pools.group_ratios"]),
  P("pools.distant_ratio", "Pool", "Tỷ lệ Distant", ["sweep:pools.group_ratios"]),
  P("pools.weight_quality", "Pool", "a — chất lượng trong Score_E", ["sweep:pools.exploration_weights"]),
  P("pools.weight_topic", "Pool", "b — chủ đề trong Score_E", ["sweep:pools.exploration_weights"]),
  P("pools.weight_novelty", "Pool", "c — mới lạ trong Score_E", ["sweep:pools.exploration_weights"]),
  P("pools.adjacent_threshold", "Pool", "Ngưỡng Jaccard Adjacent", ["sweep:pools.adjacent_threshold", "analysis:genre_jaccard"]),
  P("pools.distant_threshold", "Pool", "Ngưỡng Jaccard Distant", ["sweep:pools.distant_threshold", "analysis:genre_jaccard"]),
  P("pools.fallback_unexplored_genres", "Pool", "Thể loại Unexplored dự phòng", ["sweep:pools.fallback_unexplored_genres"]),
  P("pools.cold_start_quality_weight", "Người dùng mới", "Trọng số chất lượng (cold start)", ["sweep:pools.cold_start_quality_weight"]),
  P("pools.onboarding_boost", "Người dùng mới", "Điểm cộng onboarding (chọn pool)", ["sweep:pools.onboarding_boost"]),
  P("pools.onboarding_rating_boost", "Người dùng mới", "Điểm cộng onboarding (S_P)", ["sweep:pools.onboarding_rating_boost"]),
  P("ranking.new_movie_slots", "Phim mới", "Suất phim mới", ["sweep:ranking.new_movie_slots"]),
  P("ranking.new_movie_candidates", "Phim mới", "Số phim mới làm ứng viên", ["sweep:ranking.new_movie_candidates"]),
  P("background.fold_in_min_ratings", "Người dùng mới", "Rating để chuyển COLD_START → FOLD_IN", ["special:fold_in_min_ratings"]),
  P("background.refresh_every_interactions", "Nền", "Tương tác mới để làm mới dài hạn", ["special:refresh_every_interactions"]),
  P("background.keep_generations_per_user", "Vận hành & phương pháp", "Số generation giữ lại", [], { kind: "OPERATIONAL", note: "Lưu trữ: generation hiện hành + một bản trước cho phiên đang mở và quay lui; không ảnh hưởng điểm gợi ý." }),
];

function configValue(report, key) {
  const [section, name] = key.split(".");
  return (report.original_config || report.current_config)?.[section]?.[name];
}

const changesOf = (report) => report.cumulative_overrides || report.recommended_overrides || {};

function sweepOf(report, ref) {
  return ref.startsWith("sweep:") ? report.sweeps?.[ref.slice(6)] : null;
}

/** Decision of one parameter: verdict, proposed value and a short conclusion. */
function paramDecision(report, param) {
  if (param.kind) return { verdict: param.kind, text: param.note };
  const result = evidenceOf(report, param);
  const final = changesOf(report)[param.key];
  if (result.verdict === "MISSING") return result;
  // Changed in an earlier round: this round's sweep starts from the new value and re-tests it.
  const earlier = (report.base_overrides || {})[param.key];
  const text = earlier !== undefined
    ? `Vòng trước đổi ${value(configValue(report, param.key))} → ${value(earlier)}; vòng ${report.round || 2} kiểm tra lại: ${result.text}`
    : result.text;
  return { ...result, text, verdict: final !== undefined ? "CHANGE" : "KEEP", proposed: final };
}

/** NDCG@10 (M4) of one MF grid entry, when that entry was ranked. */
function gridNdcg(mf, factors, reg) {
  const e = mf.entries.find((x) => x.series === "grid" && x.cf.factors === factors && Math.abs(x.cf.reg - reg) < 1e-9);
  return e?.ranking?.ndcg_at_10?.mean;
}

/** Evidence text of the parameter's main experiment (this round). */
function evidenceOf(report, param) {
  const rec = report.recommended_overrides || {};
  const first = param.evidence[0];
  if (first.startsWith("sweep:")) {
    const s = sweepOf(report, first);
    if (!s || !s.decision) return { verdict: "MISSING", text: "Chưa có kết quả thực nghiệm." };
    const changed = rec[param.key] !== undefined && s.decision.verdict === "CHANGE";
    return { verdict: changed ? "CHANGE" : "KEEP", proposed: changed ? rec[param.key] : undefined, text: s.decision.text };
  }
  if (first.startsWith("special:")) {
    const item = report.special?.[first.slice(8)];
    if (!item) return { verdict: "MISSING", text: "Chưa có kết quả thực nghiệm." };
    if (first.endsWith("fold_in_min_ratings")) {
      return { verdict: item.verdict, proposed: item.verdict === "CHANGE" ? item.threshold : undefined,
        text: `${item.reason}. Giao điểm trung bình (fold-in ≥ cold start từ đó trở đi): n = ${item.mean_crossover ?? "—"}.` };
    }
    const cur = item.points.find((p) => p.new_interactions === item.current);
    return { verdict: cur && cur.diff.significant && cur.diff.mean > 0 ? "CHANGE" : "KEEP", text: refreshConclusion(item) };
  }
  if (first.startsWith("mf:")) {
    const mf = report.mf;
    if (!mf) return { verdict: "MISSING", text: "Chưa chạy nghiên cứu MF." };
    const series = first.slice(3);
    if (series === "grid") {
      const d = mf.decision;
      if (!d) return { verdict: "MISSING", text: "" };
      const changed = d.verdict === "CHANGE";
      const ties = d.ties.map((t) => {
        const n = gridNdcg(mf, t.factors, t.reg);
        return `k = ${t.factors}${n != null ? ` (NDCG@10 ${num(n)})` : ""}`;
      }).join(", ");
      const tieText = d.ties.length > 1
        ? `${d.ties.length} cấu hình chênh < 0,001 coi là hòa: ${ties}; phân xử bằng NDCG@10 → chọn k = ${d.selected.factors}, λ = ${num(d.selected.reg)} (RMSE ${num(d.selected.rmse, 5)}).`
        : `chọn k = ${d.selected.factors}, λ = ${num(d.selected.reg)}.`;
      return { verdict: d.verdict, proposed: changed ? (param.key === "cf.factors" ? d.selected.factors : d.selected.reg) : undefined,
        text: `Lưới k × λ: RMSE VALIDATION thấp nhất tại k = ${d.best.factors}, λ = ${num(d.best.reg)} (${num(d.best.rmse, 5)}); ${tieText}` };
    }
    if (series === "refit") {
      const r = mf.refit;
      if (!r) return { verdict: "MISSING", text: "" };
      const better = r.mse_diff.high < 0;
      return { verdict: better ? "KEEP" : "CHANGE", text: `RMSE trên TEST: chỉ TRAIN ${num(r.rmse_train_only, 5)} → refit ${num(r.rmse_refit, 5)} (kiểm tra một lần, không dùng TEST để chọn tham số khác).` };
    }
    const item = mf.series?.[series];
    if (!item) return { verdict: "MISSING", text: "" };
    if (series === "seed") return { verdict: "KEEP", text: `RMSE qua ${item.seeds.length} seed: ${num(item.mean, 5)} ± ${num(item.sd, 5)} (biên độ ${num(item.range, 5)}) — kết quả không phụ thuộc seed.` };
    if (series === "iterations") {
      const curve = `Đường học 40 vòng: RMSE VALIDATION thấp nhất ${num(item.best_rmse, 5)} ở vòng ${item.best_iteration}; ở vòng ${item.cap} là ${num(item.rmse_at_cap, 5)} (cao hơn ${num(item.gain_after_cap, 5)})`;
      const text = param.key === "cf.early_stopping"
        ? `${curve} trong khi RMSE TRAIN vẫn giảm — quá khớp nhẹ; dừng sớm giữ bản tốt nhất trên VALIDATION.`
        : `${curve}, dưới ngưỡng thực tế 0,001 — giới hạn ${item.cap} vòng là đủ.`;
      return { verdict: item.verdict, proposed: item.verdict === "CHANGE" ? item.best_iteration : undefined, text };
    }
    const gain = item.current_rmse - item.best_rmse;
    let text = `RMSE VALIDATION tại ${value(item.current)}: ${num(item.current_rmse, 5)}; tốt nhất ${num(item.best_rmse, 5)} tại ${value(item.best)}`;
    if (item.best === item.current || gain < 0.001) text += ` (chênh ${num(gain, 5)} < ngưỡng thực tế 0,001) → giữ.`;
    else if (!item.ranking_diff) text += ` (cải thiện ${num(gain, 5)}) nhưng chưa kiểm tra NDCG@10 → giữ.`;
    else if (item.ranking_diff.significant && item.ranking_diff.mean < 0) text += ` (cải thiện ${num(gain, 5)}) nhưng NDCG@10 giảm có ý nghĩa thống kê: ${ci(item.ranking_diff)} → giữ.`;
    else text += ` (cải thiện ${num(gain, 5)} ≥ 0,001) và NDCG@10 không giảm: ${ci(item.ranking_diff)} → đổi.`;
    return { verdict: item.verdict, proposed: item.verdict === "CHANGE" ? item.best : undefined, text };
  }
  return { verdict: "KEEP", text: "" };
}

const VERDICT = {
  KEEP: ["Giữ", "good"], CHANGE: ["Đổi", "accent"], PRODUCT: ["Quyết định sản phẩm", ""], OPERATIONAL: ["Vận hành", ""],
  LIMIT: ["Giới hạn dữ liệu", "warn"], MISSING: ["Chưa có", "bad"],
};

function Verdict({ verdict, proposed }) {
  const [label, tone] = VERDICT[verdict] || [verdict, ""];
  return <span className={`tag ${tone}`}>{label}{proposed !== undefined ? ` → ${value(proposed)}` : ""}</span>;
}

/* ------------------------------------------------------------- sweep card */
const sameValue = (a, b) => (typeof a === "number" && typeof b === "number"
  ? Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b), 1e-12) : a === b);

/**
 * Captions under the x axis: "cơ sở" = value in the configuration the sweep started from,
 * "chọn" = value kept or adopted, "ban đầu" = original design value when an earlier round changed it.
 */
function sweepNotes(sweep, report) {
  const d = sweep.default_index;
  const selected = sweep.decision.selected_index;
  const original = sweep.points.findIndex((p) => p.overrides && Object.keys(p.overrides).length > 0
    && Object.entries(p.overrides).every(([k, v]) => sameValue(configValue(report, k), v)));
  const notes = {};
  const add = (i, text) => { if (i >= 0) notes[i] = notes[i] ? `${notes[i]} · ${text}` : text; };
  if (original >= 0 && original !== d) add(original, "ban đầu");
  add(d, "cơ sở");
  add(selected, "chọn");
  return notes;
}

function SweepCard({ sweep, report }) {
  const pts = sweep.points;
  const d = sweep.default_index;
  const ref = pts[d].metrics;
  const base = ref.ndcg_at_10.mean || 1e-12;
  const rel = (m) => pts.map((p) => (p.metrics[m].mean / (ref[m].mean || 1e-12) - 1) * 100);
  const muted = new Set(pts.map((p, i) => (p.feasible ? -1 : i)).filter((i) => i >= 0));
  const composite = pts.some((p) => p.value == null);
  const series = [
    { key: "ndcg", label: "NDCG@10", values: pts.map((p) => (p.diff.mean / base) * 100),
      low: pts.map((p) => (p.diff.low / base) * 100), high: pts.map((p) => (p.diff.high / base) * 100), color: "--series-1" },
    { key: "coverage", label: "Coverage", values: rel("catalog_coverage"), color: "--series-2" },
    { key: "novelty", label: "Novelty", values: rel("novelty"), color: "--series-3" },
  ];
  const items = sweep.population === "items";
  const m = sweep.decision.comparisons || pts.length - 1;
  const notes = sweepNotes(sweep, report);
  const columns = [
    { key: "label", label: "Giá trị", format: (v, r) => <b style={{ fontWeight: r.is_default ? 800 : 500 }}>{v}{r.note ? ` (${r.note})` : ""}</b> },
    { key: "ndcg", label: "NDCG@10", num: true, format: (v) => num(v, 4) },
    { key: "diff", label: "Δ so với cơ sở (KTC 95%)", num: true, format: (v) => ci(v) },
    { key: "adj", label: `KTC hiệu chỉnh (${m} so sánh)`, num: true, format: (v) => (v ? `${signed(v.low)} … ${signed(v.high)}${v.significant ? " ✓" : ""}` : "—") },
    { key: "recall", label: "Recall@10", num: true, format: (v) => num(v, 4) },
    { key: "coverage", label: "Coverage", num: true, format: (v) => num(v, 3) },
    { key: "novelty", label: "Novelty", num: true, format: (v) => num(v, 3) },
    { key: "share", label: items ? "Phim mới/Top-10" : "Tỷ lệ khám phá", num: true, format: (v) => num(v, 3) },
    { key: "feasible", label: "Hợp lệ", format: (v, r) => (v ? "✓" : `✗ ${r.reason}`) },
  ];
  const rows = pts.map((p, i) => ({ label: p.label, note: notes[i], is_default: p.is_default, ndcg: p.metrics.ndcg_at_10.mean, diff: p.diff, adj: p.diff_adjusted,
    recall: p.metrics.recall_at_10.mean, coverage: p.metrics.catalog_coverage.mean, novelty: p.metrics.novelty.mean,
    share: items ? p.metrics.new_item_share.mean : p.metrics.exploration_share.mean, feasible: p.feasible, reason: p.infeasible_reason }));
  const users = ref.users;
  return (
    <ChartCard title={sweep.title} subtitle={`${POPULATION[sweep.population]} · ${fmtNum(users)} ca · thay đổi so với giá trị cơ sở của lượt quét (%), dải màu: KTC 95% của NDCG@10`}
      table={{ columns, rows }}>
      <PointChart labels={pts.map((p) => p.label)} series={series} connect={!composite} includeZero
        refLines={[{ y: -5, label: "−5%: ngưỡng không suy giảm" }]} mutedLabel="vi phạm ràng buộc"
        markers={{ current: d, selected: sweep.decision.selected_index, muted, notes }}
        format={(v) => pct(v)} axisFormat={(v) => `${num(v, 0)}%`} label={`Độ nhạy ${sweep.key}`}
        tooltipExtra={(i) => (
          <div className="tip-extra">
            NDCG@10 = {num(pts[i].metrics.ndcg_at_10.mean)} · Recall@10 = {num(pts[i].metrics.recall_at_10.mean)}
            {items ? ` · phim mới/Top-10 = ${num(pts[i].metrics.new_item_share.mean, 3)}` : ` · khám phá = ${num(pts[i].metrics.exploration_share.mean, 3)}`}
            {!pts[i].feasible && <div>✗ {pts[i].infeasible_reason}</div>}
          </div>
        )} />
      <p className="small text-2" style={{ marginTop: 8 }}>
        <Verdict verdict={sweep.decision.verdict} /> {sweep.decision.text}
      </p>
      {report && sweep.transform && <p className="tiny muted">Mô phỏng: {TRANSFORM[sweep.transform]}</p>}
    </ChartCard>
  );
}

const TRANSFORM = {
  mask_context_view: "điểm của các sự kiện ngữ cảnh bị ẩn, chúng trở thành VIEW (đã xem, không biết thích hay không).",
  mask_history_view: "30% rating lịch sử bị ẩn thành VIEW; vector người dùng fold-in lại từ phần rating còn lại.",
  mask_history_like: "30% rating lịch sử thành LIKE (≥ 4★) / DISLIKE (≤ 2★); vector fold-in từ phần rating còn lại.",
  onboarding: "thể loại onboarding giả lập = tối đa 3 thể loại phổ biến nhất trong các phim được chấm ≥ 4★ ở 5 sự kiện đầu.",
};

/* ---------------------------------------------------------- heatmap (2-D) */
const SEQ_BINS = 7;
function HeatmapCard({ sweep }) {
  const [rowsKey, rowValues] = sweep.grid.rows;
  const [colsKey, colValues] = sweep.grid.cols;
  const pts = sweep.points;
  const cell = (r, c) => pts.find((p) => Math.abs(p.overrides[rowsKey] - r) < 1e-9 && Math.abs(p.overrides[colsKey] - c) < 1e-9);
  const values = pts.map((p) => p.metrics.ndcg_at_10.mean);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const best = pts.reduce((b, p) => (p.metrics.ndcg_at_10.mean > b.metrics.ndcg_at_10.mean ? p : b), pts[0]);
  const bin = (v) => (hi - lo < 1e-12 ? 3 : Math.min(SEQ_BINS - 1, Math.floor(((v - lo) / (hi - lo)) * SEQ_BINS)));
  const name = (k) => (k === "ranking.rho" ? "ρ" : k === "ranking.alpha_floor" ? "α_min" : k);
  return (
    <ChartCard title={sweep.title} subtitle="NDCG@10 (M4, VALIDATION) của từng cặp giá trị; ô viền là cấu hình cơ sở của lượt quét, ★ là ô cao nhất"
      table={{ columns: [{ key: "label", label: "Cấu hình" }, { key: "ndcg", label: "NDCG@10", num: true, format: (v) => num(v) },
        { key: "diff", label: "Δ so với cơ sở", num: true, format: (v) => ci(v) }],
        rows: pts.map((p) => ({ label: p.label, ndcg: p.metrics.ndcg_at_10.mean, diff: p.diff })) }}>
      <div className="heat" style={{ gridTemplateColumns: `72px repeat(${colValues.length}, minmax(0, 1fr))` }}
        role="table" aria-label="NDCG theo rho và alpha_min">
        <div className="heat-head small">{name(rowsKey)} \ {name(colsKey)}</div>
        {colValues.map((c) => <div key={`h${c}`} className="heat-head small">{name(colsKey)} = {num(c)}</div>)}
        {rowValues.map((r) => [
          <div key={`r${r}`} className="heat-head small">{num(r)}</div>,
          ...colValues.map((c) => {
            const p = cell(r, c);
            if (!p) return <div key={`${r}-${c}`} />;
            const v = p.metrics.ndcg_at_10.mean;
            const labelled = p.is_default || p === best;
            return (
              <div key={`${r}-${c}`} tabIndex={0} className={`heat-cell seq-${bin(v)} ${p.is_default ? "current" : ""}`}
                title={`${p.label}: NDCG@10 ${num(v)} · Δ ${ci(p.diff)}`} aria-label={`${p.label}: NDCG ${num(v)}`}>
                {labelled ? <span>{num(v)}{p === best ? " ★" : ""}</span> : null}
              </div>
            );
          }),
        ])}
      </div>
      <div className="heat-legend" aria-hidden="true">
        <span>NDCG@10</span>
        <span className="heat-key-label">{num(lo)}</span>
        {Array.from({ length: SEQ_BINS }, (_, i) => <span key={i} className={`heat-cell seq-${i}`} />)}
        <span className="heat-key-label">{num(hi)}</span>
      </div>
      <p className="small text-2" style={{ marginTop: 10 }}>
        {sweep.decides === false ? "Bằng chứng về tương tác giữa hai tham số; giá trị của từng tham số do lượt quét một chiều quyết định." :
          <><Verdict verdict={sweep.decision.verdict} /> {sweep.decision.text}</>}
        {" "}Tốt nhất: {best.label} (NDCG@10 {num(best.metrics.ndcg_at_10.mean)}).
      </p>
    </ChartCard>
  );
}

/* --------------------------------------------------------------- analyses */
function SessionGapsCards({ a, current }) {
  const hist = a.histogram.map((h) => ({ label: h.label.replace(" phút", "p").replace(" giờ", "h").replace(" ngày", "d"), value: h.count, hint: h.label }));
  const rows = a.timeouts;
  const idx = rows.findIndex((r) => r.timeout_minutes === current);
  const valley = a.valley;
  return (
    <>
      <ChartCard title="Khoảng cách giữa hai rating liên tiếp của một người dùng" subtitle={`${fmtNum(a.gaps)} khoảng (TRAIN). Chỉ ${num(a.share_over_60_minutes * 100, 2)}% dài hơn 60 phút; đáy mật độ theo log-thời gian ≈ ${num(valley.valley_minutes, 0)} phút`}
        table={{ columns: [{ key: "hint", label: "Khoảng" }, { key: "value", label: "Số khoảng", num: true, format: fmtNum }], rows: hist }}>
        <ColumnChart data={hist} format={fmtNum} label="Phân bố khoảng nghỉ"
          refs={[{ at: binPos([0, 1, 5, 15, 30, 60, 120, 360, 1440, 10080, Infinity], current), label: `timeout ${num(current, 0)} phút` }]} />
      </ChartCard>
      <ChartCard title="Số phiên theo thời gian chờ hết phiên" subtitle="Vùng phẳng: mỗi lần tăng thời gian chờ, số phiên đổi rất ít — mọi giá trị trong vùng cho cùng cách tách phiên"
        table={{ columns: [{ key: "timeout_minutes", label: "Thời gian chờ (phút)", num: true }, { key: "sessions", label: "Số phiên", num: true, format: fmtNum },
          { key: "events_per_session", label: "Sự kiện/phiên", num: true, format: (v) => num(v, 1) },
          { key: "change_vs_previous", label: "Đổi so với mức trước", num: true, format: (v) => (v == null ? "—" : pct(v * 100)) }], rows }}>
        <PointChart labels={rows.map((r) => (r.timeout_minutes >= 60 ? `${num(r.timeout_minutes / 60, 1)}h` : `${r.timeout_minutes}p`))}
          series={[{ key: "s", label: "Số phiên", values: rows.map((r) => r.sessions), color: "--series-1" }]}
          markers={{ current: idx }} format={(v) => fmtNum(v)} axisFormat={(v) => `${num(v / 1000, 1)}K`} label="Số phiên theo thời gian chờ" />
      </ChartCard>
    </>
  );
}

function ContextDtCard({ a }) {
  const rows = Object.entries(a.mean_decay).map(([h, v]) => ({ label: `${h} phút`, value: v }));
  return (
    <ChartCard title="Tuổi của sự kiện ngữ cảnh tại thời điểm gợi ý" subtitle={`Trung vị ${num(a.percentiles_minutes.p50, 2)} phút, p90 ${num(a.percentiles_minutes.p90, 2)} phút — hệ số suy giảm trung bình theo chu kỳ bán rã`}
      table={{ columns: [{ key: "label", label: "Chu kỳ bán rã" }, { key: "value", label: "Hệ số trung bình", num: true, format: (v) => num(v, 3) }], rows }}>
      <HBarChart data={rows} format={(v) => num(v, 3)} max={1} />
    </ChartCard>
  );
}

function ProfilesCard({ a, cfg }) {
  const data = a.histogram.map((h) => ({ label: num(h.low, 1), value: h.count, hint: `${num(h.low, 1)} … ${num(h.high, 1)}` }));
  const at = (v) => binPos([...a.histogram.map((h) => h.low), a.histogram[a.histogram.length - 1].high], v);
  return (
    <ChartCard title="Phân bố P̃ của các thể loại đã đủ dữ liệu" subtitle={`${fmtNum(a.genres_known)} cặp người dùng–thể loại; trung vị ${num(a.percentiles.p50, 3)}; ngưỡng DISINTERESTED ≈ phân vị ${num(a.share_below_disinterested * 100, 0)}`}
      table={{ columns: [{ key: "hint", label: "Khoảng P̃" }, { key: "value", label: "Số cặp", num: true, format: fmtNum }], rows: data }}>
      <ColumnChart data={data} format={fmtNum} labelEvery={2} label="Phân bố điểm hồ sơ"
        refs={[{ at: at(cfg.profile.disinterested_threshold), label: `DIS < ${num(cfg.profile.disinterested_threshold, 2)}` },
          { at: at(cfg.profile.interested_threshold), label: `INT ≥ ${num(cfg.profile.interested_threshold, 2)}` }]} />
      <p className="tiny muted">Trung bình mỗi người dùng: {num(a.per_user.INTERESTED, 1)} INTERESTED · {num(a.per_user.WEAK_INTEREST, 1)} WEAK · {num(a.per_user.DISINTERESTED, 1)} DISINTERESTED · {num(a.per_user.UNKNOWN, 1)} UNKNOWN.</p>
    </ChartCard>
  );
}

function JaccardCard({ a, cfg }) {
  const edges = [0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 1];
  const data = edges.slice(0, -1).map((lo, i) => ({ label: `${num(lo, 2)}`, value: a.sorted_values.filter((v) => v >= lo && v < edges[i + 1]).length,
    hint: `${num(lo, 2)} … ${num(edges[i + 1], 2)}` }));
  return (
    <ChartCard title="Jaccard giữa các cặp thể loại" subtitle={`${a.pairs} cặp; trung vị ${num(a.percentiles.p50, 3)}, p75 ${num(a.percentiles.p75, 3)}, p90 ${num(a.percentiles.p90, 3)}. Mỗi người dùng có TB ${num(a.per_user_adjacent_genres, 1)} thể loại Adjacent, ${num(a.per_user_distant_genres, 1)} Distant`}
      table={{ columns: [{ key: "hint", label: "Khoảng" }, { key: "value", label: "Số cặp", num: true }], rows: data }}>
      <ColumnChart data={data} label="Phân bố Jaccard thể loại" refs={[{ at: binPos(edges, cfg.pools.distant_threshold), label: `Distant < ${num(cfg.pools.distant_threshold, 2)}` },
        { at: binPos(edges, cfg.pools.adjacent_threshold), label: `Adjacent ≥ ${num(cfg.pools.adjacent_threshold, 2)}` }]} />
    </ChartCard>
  );
}

function QualityCards({ a, cfg }) {
  const pred = a.predictor;
  const idx = pred.findIndex((p) => p.m === cfg.quality.bayes_m);
  const stab = a.stability;
  const genres = a.eligible_per_genre.map((g) => ({ label: g.genre, value: g.eligible, hint: `${g.movies} phim` }));
  return (
    <>
      <ChartCard title="Q(i) như bộ dự đoán rating VALIDATION" subtitle={`RMSE theo m; tối ưu thực nghiệm Bayes m* = σ²_trong / σ²_giữa = ${num(a.empirical_bayes.m_star, 2)}`}
        table={{ columns: [{ key: "m", label: "m", num: true }, { key: "rmse", label: "RMSE", num: true, format: (v) => num(v, 5) }], rows: pred }}>
        <PointChart labels={pred.map((p) => String(p.m))} series={[{ key: "r", label: "RMSE", values: pred.map((p) => p.rmse), color: "--series-1" }]}
          markers={{ current: idx }} format={(v) => num(v, 4)} label="RMSE của Q theo m" xTitle="m" />
        <p className="tiny muted">m lớn hơn m* là chủ ý: cổng chất lượng ưu tiên phim chắc chắn tốt (thận trọng với phim ít lượt); quyết định cuối theo NDCG@10 ở lượt quét m.</p>
      </ChartCard>
      <ChartCard title="Sai số của điểm trung bình theo số rating" subtitle="Lấy mẫu con từ phim có ≥ 200 rating: sai lệch tuyệt đối so với trung bình đầy đủ"
        table={{ columns: [{ key: "ratings", label: "Số rating", num: true }, { key: "mean_abs_error", label: "Sai số TB", num: true, format: (v) => num(v, 3) },
          { key: "p90_abs_error", label: "Sai số p90", num: true, format: (v) => num(v, 3) }], rows: stab }}>
        <PointChart labels={stab.map((s) => String(s.ratings))}
          series={[{ key: "mae", label: "Sai số trung bình", values: stab.map((s) => s.mean_abs_error), color: "--series-1" },
            { key: "p90", label: "Sai số p90", values: stab.map((s) => s.p90_abs_error), color: "--series-2" }]}
          markers={{ current: stab.findIndex((s) => s.ratings === cfg.quality.min_ratings_eligible) }} format={(v) => `${num(v, 3)}★`}
          includeZero label="Sai số theo số rating" xTitle="số rating" />
      </ChartCard>
      <ChartCard title="Số phim đạt cổng chất lượng theo thể loại" subtitle={`Cổng hiện tại: ≥ ${cfg.quality.min_ratings_eligible} rating và Q ≥ ${num(cfg.quality.min_quality_eligible, 2)}`}
        table={{ columns: [{ key: "label", label: "Thể loại" }, { key: "value", label: "Đạt cổng", num: true }, { key: "hint", label: "Tổng" }], rows: genres }}>
        <HBarChart data={genres} />
      </ChartCard>
    </>
  );
}

function SignalsCard({ a, cfg }) {
  const rows = [
    { name: "f(VIEW) — kỳ vọng f(r) của phim đã xem", data: a.expected_f, current: cfg.signals.view_long_term },
    { name: "E(VIEW) — kỳ vọng E(r)", data: a.expected_e, current: cfg.signals.view_session },
    { name: "f(LIKE) — kỳ vọng f(r) khi r ≥ 4", data: a.expected_f_given_positive, current: cfg.signals.like_signal },
    { name: "f(DISLIKE) — kỳ vọng f(r) khi r ≤ 2", data: a.expected_f_given_negative, current: cfg.signals.dislike_signal },
  ];
  return (
    <ChartCard title="Giá trị kỳ vọng của tín hiệu ngầm (từ phân bố rating TRAIN)" subtitle={`Rating TB ${num(a.mean_rating, 3)}; ${num(a.share_positive * 100, 1)}% rating ≥ 4, ${num(a.share_negative * 100, 1)}% rating ≤ 2`}>
      <DataTable columns={[{ key: "name", label: "Tín hiệu" }, { key: "data", label: "Ước lượng từ dữ liệu", num: true, format: (v) => signed(v, 3) },
        { key: "current", label: "Giá trị cấu hình", num: true, format: (v) => signed(v, 3) }]} rows={rows} />
      <p className="tiny muted" style={{ marginTop: 8 }}>Một VIEW = “đã xem nhưng không biết thích hay không”, nên giá trị hợp lý là kỳ vọng của tín hiệu trên phim đã xem; các lượt quét mô phỏng ở trên kiểm chứng trực tiếp.</p>
    </ChartCard>
  );
}

/* --------------------------------------------------------------------- MF */
function MFCards({ mf, cfg }) {
  const grid = mf.entries.filter((e) => e.series === "grid");
  const k64 = grid.filter((e) => e.cf.factors === cfg.cf.factors).sort((a, b) => a.cf.reg - b.cf.reg);
  const ks = [...new Set(grid.map((e) => e.cf.factors))].sort((a, b) => a - b);
  const bestPerK = ks.map((k) => grid.filter((e) => e.cf.factors === k).reduce((b, e) => (e.rmse < b.rmse ? e : b)));
  const curve = mf.entries.find((e) => e.series === "iterations");
  const tableRows = grid.map((e) => ({ k: e.cf.factors, reg: e.cf.reg, rmse: e.rmse, it: e.best_iteration, s: e.seconds,
    ndcg: e.ranking?.ndcg_at_10?.mean, d: e.ranking_diff }));
  const series = (name) => mf.entries.filter((e) => e.series === name);
  const biasRows = ["bias_reg_user", "bias_reg_item", "init_std"].flatMap((name) => series(name).map((e) => ({ series: name, value: e.cf[name], rmse: e.rmse })));
  return (
    <>
      <ChartCard title={`RMSE VALIDATION theo λ (k = ${cfg.cf.factors})`} subtitle={`${fmtNum(mf.validation_ratings)} rating VALIDATION; mô hình chỉ học TRAIN`}
        table={{ columns: [{ key: "k", label: "k", num: true }, { key: "reg", label: "λ", num: true, format: (v) => num(v, 2) },
          { key: "rmse", label: "RMSE", num: true, format: (v) => num(v, 5) }, { key: "it", label: "Vòng tốt nhất", num: true },
          { key: "s", label: "Thời gian (s)", num: true }, { key: "ndcg", label: "NDCG@10 (M4)", num: true, format: (v) => num(v) },
          { key: "d", label: "Δ NDCG", num: true, format: (v) => ci(v) }], rows: tableRows }}>
        <PointChart labels={k64.map((e) => num(e.cf.reg, 2))} series={[{ key: "r", label: "RMSE", values: k64.map((e) => e.rmse), color: "--series-1" }]}
          markers={{ current: k64.findIndex((e) => Math.abs(e.cf.reg - cfg.cf.reg) < 1e-9) }} format={(v) => num(v, 4)} label="RMSE theo lambda" xTitle="λ" />
      </ChartCard>
      <ChartCard title="RMSE tốt nhất theo số nhân tố k" subtitle="Mỗi k lấy λ tốt nhất; thời gian huấn luyện trong bảng"
        table={{ columns: [{ key: "k", label: "k", num: true }, { key: "reg", label: "λ tốt nhất", num: true, format: (v) => num(v, 2) },
          { key: "rmse", label: "RMSE", num: true, format: (v) => num(v, 5) }, { key: "s", label: "Thời gian (s)", num: true }],
          rows: bestPerK.map((e) => ({ k: e.cf.factors, reg: e.cf.reg, rmse: e.rmse, s: e.seconds })) }}>
        <PointChart labels={bestPerK.map((e) => String(e.cf.factors))} series={[{ key: "r", label: "RMSE", values: bestPerK.map((e) => e.rmse), color: "--series-1" }]}
          markers={{ current: bestPerK.findIndex((e) => e.cf.factors === cfg.cf.factors) }} format={(v) => num(v, 4)} label="RMSE theo k" xTitle="k" />
      </ChartCard>
      {curve && (
        <ChartCard title="Đường học ALS (40 vòng, không dừng sớm)" subtitle={`Giới hạn hiện tại ${cfg.cf.iterations} vòng; RMSE TRAIN tiếp tục giảm trong khi VALIDATION bão hòa`}
          table={{ columns: [{ key: "it", label: "Vòng", num: true }, { key: "train", label: "TRAIN", num: true, format: (v) => num(v, 5) },
            { key: "val", label: "VALIDATION", num: true, format: (v) => num(v, 5) }],
            rows: curve.curve.map((v, i) => ({ it: i + 1, val: v, train: curve.train_curve[i] })) }}>
          <PointChart labels={curve.curve.map((_, i) => (i % 5 === 4 || i === 0 ? String(i + 1) : ""))}
            tipLabels={curve.curve.map((_, i) => `Vòng ${i + 1}`)}
            series={[{ key: "val", label: "VALIDATION", values: curve.curve, color: "--series-1" },
              { key: "train", label: "TRAIN", values: curve.train_curve, color: "--series-2" }]}
            markers={{ current: cfg.cf.iterations - 1 }} format={(v) => num(v, 4)} label="Đường học ALS" xTitle="vòng lặp" />
        </ChartCard>
      )}
      <ChartCard title="Hệ số điều chuẩn bias và khởi tạo" subtitle="RMSE VALIDATION khi đổi từng tham số (các tham số khác giữ nguyên)">
        <DataTable columns={[{ key: "series", label: "Tham số", format: (v) => ({ bias_reg_user: "λ_bu", bias_reg_item: "λ_bi", init_std: "init_std" }[v]) },
          { key: "value", label: "Giá trị", num: true, format: (v) => num(v, 3) }, { key: "rmse", label: "RMSE", num: true, format: (v) => num(v, 5) }]}
          rows={biasRows} />
        {mf.refit && <p className="small text-2" style={{ marginTop: 8 }}>Kiểm tra refit trên TEST ({fmtNum(mf.refit.test_ratings)} rating): chỉ TRAIN {num(mf.refit.rmse_train_only, 5)} → TRAIN + VALIDATION {num(mf.refit.rmse_refit, 5)} (Δ MSE {ci(mf.refit.mse_diff, 5)}).</p>}
      </ChartCard>
    </>
  );
}

function FoldInCard({ item }) {
  const pts = item.points;
  return (
    <ChartCard title="Chuyển từ cold start sang fold-in sau n rating" subtitle={`${fmtNum(pts[0].users)} người dùng mới mô phỏng; NDCG@10 trên 30 rating kế tiếp`}
      table={{ columns: [{ key: "n", label: "n", num: true }, { key: "cold", label: "COLD_START", num: true, format: (v) => num(v) },
        { key: "fold", label: "FOLD_IN", num: true, format: (v) => num(v) }, { key: "diff", label: "FOLD_IN − COLD_START", num: true, format: (v) => ci(v) }],
        rows: pts.map((p) => ({ n: p.n, cold: p.cold_start.mean, fold: p.fold_in.mean, diff: p.diff })) }}>
      <PointChart labels={pts.map((p) => String(p.n))}
        series={[{ key: "cold", label: "COLD_START", values: pts.map((p) => p.cold_start.mean), low: pts.map((p) => p.cold_start.low), high: pts.map((p) => p.cold_start.high), color: "--series-2" },
          { key: "fold", label: "FOLD_IN", values: pts.map((p) => p.fold_in.mean), low: pts.map((p) => p.fold_in.low), high: pts.map((p) => p.fold_in.high), color: "--series-1" }]}
        markers={{ current: pts.findIndex((p) => p.n === item.current), selected: pts.findIndex((p) => p.n === item.threshold) }}
        format={(v) => num(v, 4)} label="Cold start và fold-in theo số rating" xTitle="n (số rating của người dùng mới)" />
      <p className="small text-2" style={{ marginTop: 8 }}><Verdict verdict={item.verdict} proposed={item.verdict === "CHANGE" ? item.threshold : undefined} /> {item.reason}. Giao điểm trung bình tại n = {item.mean_crossover ?? "—"}.</p>
    </ChartCard>
  );
}

/** Conclusion of the background-refresh simulation (shared by the evidence table and its card). */
function refreshConclusion(item) {
  const pts = item.points;
  const cur = pts.find((p) => p.new_interactions === item.current);
  const ks = pts.map((p) => p.new_interactions).join(", ");
  const significant = pts.filter((p) => p.diff.significant);
  const at = cur ? ` (tại ${item.current}: ${pct(cur.relative_gain * 100)}; Δ ${signed(cur.diff.mean)}, KTC 95% ${signed(cur.diff.low)} … ${signed(cur.diff.high)})` : "";
  if (significant.length) {
    return `Làm mới có lợi ích có ý nghĩa thống kê tại k = ${significant.map((p) => p.new_interactions).join(", ")}${at}.`;
  }
  return `Không k nào trong {${ks}} cho chênh lệch NDCG@10 có ý nghĩa thống kê${at}: tương tác gần đây đã được thành phần phiên khai thác. `
    + `Giữ ${item.current} vì chi phí (${cur ? fmtNum(cur.jobs_per_1000_interactions) : "—"} job / 1.000 tương tác) và độ tươi của hồ sơ, không vì độ chính xác.`;
}

function RefreshCard({ item }) {
  const pts = item.points;
  return (
    <ChartCard title="Lợi ích của việc làm mới hồ sơ dài hạn sau k tương tác" subtitle="NDCG@10 khi cập nhật hồ sơ + fold-in so với giữ trạng thái cũ (%), và số job nền / 1.000 tương tác"
      table={{ columns: [{ key: "k", label: "k", num: true }, { key: "users", label: "Người dùng", num: true }, { key: "gain", label: "Lợi ích NDCG", num: true, format: (v) => pct(v) },
        { key: "diff", label: "Δ NDCG", num: true, format: (v) => ci(v) }, { key: "jobs", label: "Job / 1.000 tương tác", num: true }],
        rows: pts.map((p) => ({ k: p.new_interactions, users: p.users, gain: p.relative_gain * 100, diff: p.diff, jobs: p.jobs_per_1000_interactions })) }}>
      <PointChart labels={pts.map((p) => String(p.new_interactions))}
        series={[{ key: "g", label: "Lợi ích NDCG@10", values: pts.map((p) => p.relative_gain * 100),
          low: pts.map((p) => (p.diff.low / Math.max(p.stale.mean, 1e-12)) * 100), high: pts.map((p) => (p.diff.high / Math.max(p.stale.mean, 1e-12)) * 100), color: "--series-1" }]}
        markers={{ current: pts.findIndex((p) => p.new_interactions === item.current) }} includeZero format={(v) => pct(v)}
        axisFormat={(v) => `${num(v, 0)}%`} label="Lợi ích làm mới theo số tương tác" xTitle="k (tương tác mới chưa vào hồ sơ dài hạn)" />
      <p className="small text-2" style={{ marginTop: 8 }}><Verdict verdict="KEEP" /> {refreshConclusion(item)}</p>
    </ChartCard>
  );
}

/* ---------------------------------------------------------- confirmation */
const POP_LABEL = { known: "Người dùng có lịch sử (VALIDATION)", cold: "Người dùng mới mô phỏng", items: "Thế giới có phim mới mô phỏng" };

function Combined({ report }) {
  const c = report.combined;
  if (!c) return null;
  const rows = Object.entries(c.populations).flatMap(([pop, entry]) => ["M1", "M4"].map((v) => ({
    pop: POP_LABEL[pop] || pop, variant: v, cases: entry.cases, base: entry[v].baseline.ndcg_at_10.mean,
    tuned: entry[v].combined.ndcg_at_10.mean, diff: entry[v].diff.ndcg_at_10, nov0: entry[v].baseline.novelty.mean,
    nov1: entry[v].combined.novelty.mean, cov0: entry[v].baseline.catalog_coverage.mean, cov1: entry[v].combined.catalog_coverage.mean,
  })));
  return (
    <section className="card stack">
      <div className="card-title">
        <h3><Icon name="layers" size={18} /> Kiểm tra kết hợp trên VALIDATION</h3>
        <span className="muted small">Mọi thay đổi đề xuất áp dụng cùng lúc, so với cấu hình ban đầu, ghép cặp trên toàn bộ ca</span>
      </div>
      <DataTable columns={[{ key: "pop", label: "Tập" }, { key: "variant", label: "Biến thể" }, { key: "cases", label: "Ca", num: true, format: fmtNum },
        { key: "base", label: "NDCG@10 ban đầu", num: true, format: (v) => num(v) }, { key: "tuned", label: "NDCG@10 kết hợp", num: true, format: (v) => num(v) },
        { key: "diff", label: "Δ (KTC 95%)", num: true, format: (v) => ci(v) }, { key: "nov0", label: "Novelty", num: true, format: (v, r) => `${num(v, 3)} → ${num(r.nov1, 3)}` },
        { key: "cov0", label: "Coverage", num: true, format: (v, r) => `${num(v, 3)} → ${num(r.cov1, 3)}` }]} rows={rows} />
      {c.populations.items && (
        <p className="tiny muted">Thế giới có phim mới dùng lại mô hình MF của chính nó (không huấn luyện lại theo các tham số MF) nên M1 ở đó
          không đổi; các thay đổi về tín hiệu, tương đồng CONTENT, pool, phiên và xếp hạng được áp dụng đầy đủ.</p>
      )}
    </section>
  );
}

function Confirmation({ report }) {
  const c = report.confirmation;
  const val = report.baseline?.known;
  const rows = ["M1", "M2", "M3", "M4"].map((v) => ({ variant: v, val: val?.[v]?.ndcg_at_10?.mean,
    base: c?.baseline?.[v]?.ndcg_at_10?.mean, tuned: c?.tuned?.[v]?.ndcg_at_10?.mean, diff: c?.diffs?.[v]?.ndcg_at_10,
    recall: c?.diffs?.[v]?.recall_at_10, cov0: c?.baseline?.[v]?.catalog_coverage?.mean, cov1: c?.tuned?.[v]?.catalog_coverage?.mean }));
  return (
    <section className="card stack">
      <div className="card-title">
        <h3><Icon name="check" size={18} /> Xác nhận trên TEST</h3>
        {c && <span className="muted small">Snapshot sạch #{c.baseline_pipeline_run_id} (cấu hình cũ) và #{c.tuned_pipeline_run_id} (đã điều chỉnh) · {fmtNum(c.baseline.users)} người dùng TEST + {c.baseline.new_users} người dùng mới thật</span>}
      </div>
      {!c ? <p className="muted small">Chưa xác nhận. Chạy <span className="cmd">python -m scripts.confirm_parameters</span> sau khi nghiên cứu xong.</p> : (
        <DataTable columns={[{ key: "variant", label: "Biến thể" }, { key: "base", label: "NDCG@10 cũ", num: true, format: (v) => num(v) },
          { key: "tuned", label: "NDCG@10 mới", num: true, format: (v) => num(v) }, { key: "diff", label: "Δ NDCG@10 (ghép cặp)", num: true, format: (v) => ci(v) },
          { key: "recall", label: "Δ Recall@10", num: true, format: (v) => ci(v) }, { key: "cov0", label: "Coverage cũ", num: true, format: (v) => num(v, 3) },
          { key: "cov1", label: "Coverage mới", num: true, format: (v) => num(v, 3) }]} rows={rows} />
      )}
      {c && <p className="tiny muted">Thay đổi áp dụng: {Object.entries(c.overrides).map(([k, v]) => `${k} = ${value(v)}`).join("; ") || "không có"}.</p>}
    </section>
  );
}

/* ------------------------------------------------------------------- page */
export default function ExperimentsAdmin() {
  const [studies, setStudies] = useState([]);
  const [studyId, setStudyId] = useState("latest");
  const [report, setReport] = useState(undefined);
  const [error, setError] = useState(null);
  const [params, setParams] = useSearchParams();
  const group = GROUPS.includes(params.get("group")) ? params.get("group") : "Tất cả";
  const setGroup = (g) => setParams(g === "Tất cả" ? {} : { group: g }, { replace: true });
  useEffect(() => { api("/models/experiments").then(setStudies).catch(() => {}); }, []);
  useEffect(() => {
    setReport(undefined);
    api(`/models/experiments/${studyId}`).then((r) => { setReport(r); setError(null); })
      .catch((err) => { if (err.status === 404) setReport(null); else setError(err); });
  }, [studyId]);
  const decisions = useMemo(() => (report ? PARAMS.map((p) => ({ ...p, current: configValue(report, p.key), ...paramDecision(report, p) })) : []), [report]);
  if (error) return <ErrorNotice error={error} />;
  if (report === undefined) return <Spinner />;
  if (report === null) {
    return (
      <Empty icon="chart" title="Chưa có nghiên cứu tham số">
        Chạy <span className="cmd">python -m scripts.run_experiments</span> (khoảng 1–1,5 giờ) để tạo bằng chứng cho mọi tham số.
      </Empty>
    );
  }
  const proto = report.protocol;
  const cfg = report.current_config;
  const shown = decisions.filter((d) => group === "Tất cả" || d.group === group);
  const changed = decisions.filter((d) => d.verdict === "CHANGE");
  const base = report.base_overrides || {};
  const withEvidence = decisions.filter((d) => !["PRODUCT", "OPERATIONAL", "MISSING"].includes(d.verdict));
  const inGroup = (g) => group === "Tất cả" || group === g;
  const sweepsOf = (g) => Object.values(report.sweeps).filter((s) => s.group === g && s.points);
  const an = report.analyses;
  return (
    <div className="stack-lg">
      <div className="page-head" style={{ marginBottom: 0 }}>
        <div>
          <h1>Thực nghiệm tham số</h1>
          <p>Bằng chứng thực nghiệm cho từng tham số gợi ý: quét độ nhạy trên VALIDATION, mô phỏng và phân tích dữ liệu.</p>
        </div>
        {studies.length > 1 && (
          <select className="select" style={{ width: "auto" }} value={studyId} onChange={(e) => setStudyId(e.target.value)}>
            <option value="latest">Mới nhất</option>
            {studies.map((s) => <option key={s.study_id} value={s.study_id}>#{s.study_id} · {fmtDate(s.created_at, true)}</option>)}
          </select>
        )}
      </div>

      <div className="kpis">
        <StatTile label="Tham số có bằng chứng" value={`${withEvidence.length}/${decisions.length}`} hint="còn lại: quyết định sản phẩm / vận hành" />
        <StatTile label="Tham số thay đổi so với ban đầu" value={changed.length} hint={`vòng ${report.round || 1}${Object.keys(base).length ? ` · bắt đầu từ ${Object.keys(base).length} thay đổi của vòng trước` : ""}`} />
        <StatTile label="Ca đánh giá mỗi điểm" value={fmtNum(proto.sample_cases)} hint={`${fmtNum(proto.known_cases)} ca VALIDATION · ${fmtNum(proto.cold_cases)} người dùng mới mô phỏng`} />
        <StatTile label="NDCG@10 (M4, VALIDATION)" value={num(report.baseline?.known?.M4?.ndcg_at_10?.mean)} hint={`M1: ${num(report.baseline?.known?.M1?.ndcg_at_10?.mean)}`} />
        <StatTile label="Thời gian chạy" value={`${num(report.duration_seconds / 60, 0)} phút`} hint={`${proto.tasks} tác vụ · ${fmtDate(report.created_at, true)}`} />
      </div>

      <section className="card stack">
        <h3><Icon name="layers" size={18} /> Giao thức</h3>
        <p className="small text-2">
          Mô hình và mọi đặc trưng chỉ học từ <b>TRAIN</b>; mỗi người dùng phát lại chuỗi <b>VALIDATION</b> của mình: {proto.context_size} sự kiện đầu làm ngữ cảnh phiên,
          phim được chấm ≥ 4★ sau đó là mục tiêu. {fmtNum(proto.world.simulated_new_users)} người dùng được tách khỏi huấn luyện làm người dùng mới mô phỏng; TEST và
          100 người dùng giữ lại chỉ dùng cho bước xác nhận. Mỗi lần chỉ đổi một tham số so với cấu hình hiện tại, so sánh <b>ghép cặp</b> trên cùng {fmtNum(proto.sample_cases)} ca.
        </p>
        <p className="small text-2">
          <b>Quy tắc chọn:</b> giá trị có NDCG@10 (M4) cao nhất trong các giá trị thỏa ràng buộc thiết kế — tỷ lệ khám phá ≥ {num(proto.min_exploration_share * 100, 0)}%,
          Novelty và Coverage không giảm quá {num(proto.non_inferiority * 100, 0)}% — và chỉ đổi khi khoảng tin cậy của chênh lệch NDCG, <b>đã hiệu chỉnh Bonferroni</b> cho số giá trị
          thử trong lượt quét, không chứa 0. MF chọn theo RMSE VALIDATION (chênh &lt; 0,001 coi là hòa, phân xử bằng NDCG@10; bias chỉ đổi nếu NDCG@10 không giảm).
          {(report.round || 1) > 1 && <> Đây là <b>vòng {report.round}</b>: mọi tham số được quét lại quanh cấu hình đã chấp nhận ở vòng trước, nên mỗi giá trị cuối cùng được so với các giá trị lân cận khi các tham số khác đã ở giá trị cuối.</>}
        </p>
      </section>

      <Combined report={report} />
      <Confirmation report={report} />

      <div className="row" role="group" aria-label="Nhóm tham số">
        {["Tất cả", ...GROUPS].map((g) => (
          <button key={g} className={group === g ? "chip on" : "chip"} onClick={() => setGroup(g)}>{g}</button>
        ))}
      </div>

      <section className="card">
        <h3 style={{ marginBottom: 10 }}>Bảng bằng chứng ({shown.length} tham số)</h3>
        <DataTable columns={[{ key: "group", label: "Nhóm" }, { key: "label", label: "Tham số", format: (v, r) => <span title={r.key}><b>{v}</b><br /><span className="tiny muted">{r.key}</span></span> },
          { key: "current", label: "Ban đầu", num: true, format: (v) => value(v) },
          { key: "verdict", label: "Kết luận", format: (v, r) => <Verdict verdict={v} proposed={r.proposed} /> },
          { key: "text", label: "Bằng chứng", format: (v) => <span className="small">{v}</span> }]} rows={shown} />
      </section>

      {GROUPS.map((g) => {
        if (!inGroup(g)) return null;
        const cards = [];
        sweepsOf(g).forEach((s) => cards.push(s.grid ? <HeatmapCard key={s.key} sweep={s} /> : <SweepCard key={s.key} sweep={s} report={report} />));
        if (g === "Phiên" && an?.session_gaps) cards.push(<SessionGapsCards key="gaps" a={an.session_gaps} current={cfg.session.timeout_minutes} />);
        if (g === "Phiên" && an?.context_dt) cards.push(<ContextDtCard key="dt" a={an.context_dt} />);
        if (g === "Tín hiệu" && an?.signals) cards.push(<SignalsCard key="sig" a={an.signals} cfg={cfg} />);
        if (g === "Hồ sơ" && an?.profiles) cards.push(<ProfilesCard key="prof" a={an.profiles} cfg={cfg} />);
        if (g === "Pool" && an?.genre_jaccard) cards.push(<JaccardCard key="jac" a={an.genre_jaccard} cfg={cfg} />);
        if (g === "Chất lượng" && an?.quality) cards.push(<QualityCards key="q" a={an.quality} cfg={cfg} />);
        if (g === "Collaborative Filtering" && report.mf) cards.push(<MFCards key="mf" mf={report.mf} cfg={cfg} />);
        if (g === "Người dùng mới" && report.special?.fold_in_min_ratings) cards.push(<FoldInCard key="fold" item={report.special.fold_in_min_ratings} />);
        if (g === "Nền" && report.special?.refresh_every_interactions) cards.push(<RefreshCard key="ref" item={report.special.refresh_every_interactions} />);
        if (!cards.length) return null;
        return (
          <section key={g} className="stack">
            <h2>{g}</h2>
            <div className="evidence-grid">{cards}</div>
          </section>
        );
      })}

      <p className="tiny muted">Chạy lại: <span className="cmd">python -m scripts.run_experiments</span> rồi <span className="cmd">python -m scripts.confirm_parameters</span>.
        Báo cáo lưu ở <span className="cmd">artifacts/experiments/</span> và bảng <span className="cmd">ml.model_runs</span> (model_name = parameter_study).</p>
    </div>
  );
}
