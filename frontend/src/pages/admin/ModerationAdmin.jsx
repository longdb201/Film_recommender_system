import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtDate, fmtNum, timeAgo } from "../../api.js";
import { useAuth } from "../../auth.jsx";
import { Icon } from "../../components/Icon.jsx";
import { Empty, Spinner, StarRating, useToast } from "../../ui.jsx";

export function UsersAdmin() {
  const { user } = useAuth();
  const toast = useToast();
  const [q, setQ] = useState("");
  const [role, setRole] = useState("");
  const [active, setActive] = useState("");
  const [data, setData] = useState(null);

  const load = useCallback(() => api("/admin/accounts", { params: { q, role, active, limit: 100 } }).then(setData)
    .catch((err) => toast(err.message, "error")), [q, role, active, toast]);
  useEffect(() => { const t = setTimeout(load, 250); return () => clearTimeout(t); }, [load]);

  const patch = async (account, body, message) => {
    try {
      await api(`/admin/accounts/${account.account_id}`, { method: "PATCH", body });
      toast(message, "good");
      load();
    } catch (err) { toast(err.message, "error"); }
  };

  return (
    <div className="stack">
      <div className="page-head" style={{ marginBottom: 0 }}>
        <div><h1>Người dùng</h1><p>Phân quyền và khóa tài khoản vi phạm. Tài khoản bị khóa không thể đăng nhập; token đang dùng bị từ chối ngay.</p></div>
      </div>
      <div className="row">
        <div className="search" style={{ display: "block", maxWidth: 360 }}>
          <Icon name="search" size={18} />
          <input className="input" placeholder="Email hoặc tên…" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
        <select className="select" style={{ width: "auto" }} value={role} onChange={(e) => setRole(e.target.value)}>
          <option value="">Mọi vai trò</option><option value="USER">Người dùng</option><option value="ADMIN">Quản trị viên</option>
        </select>
        <select className="select" style={{ width: "auto" }} value={active} onChange={(e) => setActive(e.target.value)}>
          <option value="">Mọi trạng thái</option><option value="true">Đang hoạt động</option><option value="false">Bị khóa</option>
        </select>
        {data && <span className="muted small">{data.total} tài khoản</span>}
      </div>
      {!data ? <Spinner /> : (
        <div className="card table-wrap" style={{ padding: 0 }}>
          <table className="table">
            <thead><tr><th>Tài khoản</th><th>Vai trò</th><th>Trạng thái</th><th className="num">Hồ sơ</th><th className="num">Tương tác</th>
              <th className="num">Review</th><th>Hoạt động gần nhất</th><th></th></tr></thead>
            <tbody>
              {data.items.map((a) => {
                const self = a.user_id === user.user_id || a.email === user.email;
                return (
                  <tr key={a.account_id}>
                    <td><b>{a.display_name || "—"}</b><div className="tiny muted">{a.email} · từ {fmtDate(a.created_at)}</div></td>
                    <td>{a.role === "ADMIN" ? <span className="tag violet">Quản trị</span> : <span className="tag">Người dùng</span>}</td>
                    <td>{a.is_active ? <span className="tag good">Hoạt động</span> : <span className="tag bad">Bị khóa</span>}</td>
                    <td className="num">{a.profiles}</td>
                    <td className="num">{fmtNum(a.interactions)}</td>
                    <td className="num">{a.reviews}</td>
                    <td className="muted small">{a.last_active ? timeAgo(a.last_active) : "—"}</td>
                    <td className="nowrap">
                      {!self && (a.is_active
                        ? <button className="btn sm danger" onClick={() => patch(a, { is_active: false }, "Đã khóa tài khoản")}><Icon name="lock" size={14} /> Khóa</button>
                        : <button className="btn sm ghost" onClick={() => patch(a, { is_active: true }, "Đã mở khóa")}><Icon name="unlock" size={14} /> Mở khóa</button>)}
                      {!self && (a.role === "ADMIN"
                        ? <button className="btn sm ghost" onClick={() => patch(a, { role: "USER" }, "Đã hạ quyền")}>Hạ quyền</button>
                        : <button className="btn sm ghost" onClick={() => patch(a, { role: "ADMIN" }, "Đã cấp quyền quản trị")}>Cấp quyền QT</button>)}
                      {self && <span className="tiny muted">Tài khoản của bạn</span>}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export function ReviewsAdmin() {
  const toast = useToast();
  const [reported, setReported] = useState(true);
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const [data, setData] = useState(null);

  const load = useCallback(() => api("/admin/reviews", { params: { reported, status, q, limit: 100 } }).then(setData)
    .catch((err) => toast(err.message, "error")), [reported, status, q, toast]);
  useEffect(() => { const t = setTimeout(load, 250); return () => clearTimeout(t); }, [load]);

  const moderate = async (r, next) => {
    const note = next === "HIDDEN" ? window.prompt("Lý do ẩn (gửi tới tác giả):", "Vi phạm quy định cộng đồng") : null;
    if (next === "HIDDEN" && note === null) return;
    await api(`/admin/reviews/${r.review_id}`, { method: "PATCH", body: { status: next, note } });
    toast(next === "HIDDEN" ? "Đã ẩn đánh giá và thông báo cho tác giả" : "Đã hiển thị lại và xóa các báo cáo", "good");
    load();
  };
  const remove = async (r) => {
    if (!window.confirm("Xóa vĩnh viễn đánh giá này?")) return;
    await api(`/admin/reviews/${r.review_id}`, { method: "DELETE" });
    load();
  };

  return (
    <div className="stack">
      <div className="page-head" style={{ marginBottom: 0 }}>
        <div><h1>Kiểm duyệt đánh giá</h1><p>Xử lý các đánh giá bị báo cáo: ẩn (kèm lý do gửi tác giả), hiển thị lại hoặc xóa.</p></div>
      </div>
      <div className="row">
        <label className="check"><input type="checkbox" checked={reported} onChange={(e) => setReported(e.target.checked)} /> Chỉ đánh giá bị báo cáo</label>
        <select className="select" style={{ width: "auto" }} value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">Mọi trạng thái</option><option value="VISIBLE">Đang hiển thị</option><option value="HIDDEN">Đã ẩn</option>
        </select>
        <div className="search" style={{ display: "block", maxWidth: 320 }}>
          <Icon name="search" size={18} />
          <input className="input" placeholder="Nội dung, phim, tác giả…" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
      </div>
      {!data ? <Spinner /> : data.items.length === 0 ? <Empty icon="shield" title="Không có đánh giá nào cần xử lý" /> : (
        <div className="stack" style={{ gap: 10 }}>
          {data.items.map((r) => (
            <div key={r.review_id} className="card stack" style={{ gap: 8 }}>
              <div className="row between">
                <div>
                  <Link to={`/movies/${r.movie_id}`} style={{ fontWeight: 700 }}>{r.movie_title}</Link>
                  <span className="muted small"> · {r.author} · {timeAgo(r.created_at)}</span>
                </div>
                <div className="row">
                  {r.report_count > 0 && <span className="tag bad"><Icon name="flag" size={12} /> {r.report_count} báo cáo</span>}
                  {r.status === "HIDDEN" ? <span className="tag warn">Đã ẩn</span> : <span className="tag good">Hiển thị</span>}
                  {r.has_spoiler && <span className="tag">Spoiler</span>}
                  {r.rating && <StarRating value={r.rating} readOnly size={13} />}
                </div>
              </div>
              {r.title && <b>{r.title}</b>}
              <p className="text-2 small" style={{ whiteSpace: "pre-wrap" }}>{r.content}</p>
              {r.report_reasons && <div className="notice warn small">Lý do báo cáo: {r.report_reasons}</div>}
              {r.moderation_note && <div className="tiny muted">Ghi chú kiểm duyệt: {r.moderation_note}</div>}
              <div className="row">
                {r.status === "VISIBLE"
                  ? <button className="btn sm danger" onClick={() => moderate(r, "HIDDEN")}><Icon name="eye" size={14} /> Ẩn</button>
                  : <button className="btn sm ghost" onClick={() => moderate(r, "VISIBLE")}><Icon name="check" size={14} /> Hiển thị lại</button>}
                {r.status === "VISIBLE" && r.report_count > 0 &&
                  <button className="btn sm ghost" onClick={() => moderate(r, "VISIBLE")}>Bỏ qua báo cáo</button>}
                <button className="btn sm ghost" onClick={() => remove(r)}><Icon name="trash" size={14} /> Xóa</button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function CollectionsAdmin() {
  const toast = useToast();
  const [items, setItems] = useState(null);
  const load = useCallback(() => api("/admin/collections").then(setItems), []);
  useEffect(() => { load(); }, [load]);
  const toggle = async (c) => {
    await api(`/admin/collections/${c.collection_id}`, { method: "PATCH", body: { is_featured: !c.is_featured } });
    toast(c.is_featured ? "Đã bỏ khỏi trang chủ" : "Đã đưa lên trang chủ", "good");
    load();
  };
  return (
    <div className="stack">
      <div className="page-head" style={{ marginBottom: 0 }}>
        <div><h1>Bộ sưu tập nổi bật</h1>
          <p>Chọn bộ sưu tập công khai để hiển thị trên trang chủ và trang Bộ sưu tập. Tạo bộ sưu tập biên tập trong Thư viện của bạn.</p></div>
        <Link to="/library/collections" className="btn ghost"><Icon name="plus" size={16} /> Tạo bộ sưu tập</Link>
      </div>
      {!items ? <Spinner /> : items.length === 0 ? <Empty icon="layers" title="Chưa có bộ sưu tập công khai nào" /> : (
        <div className="card table-wrap" style={{ padding: 0 }}>
          <table className="table">
            <thead><tr><th>Bộ sưu tập</th><th>Chủ sở hữu</th><th className="num">Số phim</th><th>Cập nhật</th><th></th></tr></thead>
            <tbody>
              {items.map((c) => (
                <tr key={c.collection_id}>
                  <td><Link to={`/collections/${c.collection_id}`} style={{ fontWeight: 600 }}>{c.name}</Link>
                    {c.description && <div className="tiny muted">{c.description}</div>}</td>
                  <td>{c.owner}</td>
                  <td className="num">{c.size}</td>
                  <td className="muted small">{fmtDate(c.updated_at)}</td>
                  <td><button className={c.is_featured ? "btn sm primary" : "btn sm ghost"} onClick={() => toggle(c)}>
                    <Icon name="star" size={14} filled={c.is_featured} /> {c.is_featured ? "Nổi bật" : "Đặt nổi bật"}</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
