import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, AVATAR_COLORS } from "../api.js";
import { useAuth } from "../auth.jsx";
import { Avatar } from "../components/Header.jsx";
import { Icon } from "../components/Icon.jsx";
import { Modal, Spinner, useToast } from "../ui.jsx";

function ProfileForm({ initial, onSave, onClose, title, canBeKids = true }) {
  const [form, setForm] = useState(initial);
  return (
    <Modal title={title} onClose={onClose}
      footer={<><button className="btn ghost" onClick={onClose}>Hủy</button>
        <button className="btn primary" disabled={!form.name.trim()} onClick={() => onSave(form)}>Lưu</button></>}>
      <div className="row"><Avatar name={form.name} color={form.avatar_color} size="lg" /></div>
      <label className="field">Tên hồ sơ<input className="input" autoFocus maxLength={60} value={form.name}
        onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
      <div className="field">Màu đại diện
        <div className="row">
          {Object.entries(AVATAR_COLORS).map(([key, hex]) => (
            <button key={key} type="button" aria-label={key} onClick={() => setForm({ ...form, avatar_color: key })}
              style={{ width: 30, height: 30, borderRadius: 999, background: hex, cursor: "pointer",
                border: form.avatar_color === key ? "3px solid var(--text)" : "2px solid transparent" }} />
          ))}
        </div>
      </div>
      {canBeKids && (
        <label className="check"><input type="checkbox" checked={form.is_kids} onChange={(e) => setForm({ ...form, is_kids: e.target.checked })} />
          Hồ sơ trẻ em — chỉ hiển thị phim hoạt hình / thiếu nhi, ẩn kinh dị, tội phạm, chiến tranh…</label>
      )}
    </Modal>
  );
}

export default function ProfilesPage() {
  const { switchProfile, refresh } = useAuth();
  const toast = useToast();
  const navigate = useNavigate();
  const [profiles, setProfiles] = useState(null);
  const [managing, setManaging] = useState(false);
  const [editing, setEditing] = useState(null);

  const load = useCallback(() => api("/auth/profiles").then(setProfiles), []);
  useEffect(() => { load(); }, [load]);

  const choose = async (p) => {
    if (managing) { setEditing(p); return; }
    if (!p.is_current) await switchProfile(p.profile_id);
    toast(`Đang xem với hồ sơ “${p.name}”`, "good");
    navigate("/");
  };
  const save = async (form) => {
    try {
      if (editing === "new") await api("/auth/profiles", { method: "POST", body: form });
      else await api(`/auth/profiles/${editing.profile_id}`, { method: "PATCH", body: form });
      setEditing(null);
      await load();
      await refresh();
    } catch (err) { toast(err.message, "error"); }
  };
  const remove = async (p) => {
    if (!window.confirm(`Xóa hồ sơ “${p.name}” cùng toàn bộ lịch sử và danh sách của hồ sơ này?`)) return;
    try {
      await api(`/auth/profiles/${p.profile_id}`, { method: "DELETE" });
      load();
    } catch (err) { toast(err.message, "error"); }
  };

  if (!profiles) return <Spinner />;
  return (
    <div className="stack-lg" style={{ textAlign: "center", paddingTop: 30 }}>
      <div>
        <h1>{managing ? "Quản lý hồ sơ" : "Ai đang xem?"}</h1>
        <p className="muted" style={{ marginTop: 8 }}>Mỗi hồ sơ có gu phim, phiên xem, danh sách và gợi ý riêng.</p>
      </div>
      <div className="profiles">
        {profiles.map((p) => (
          <div key={p.profile_id} style={{ display: "grid", gap: 8, justifyItems: "center" }}>
            <button className="profile-tile" onClick={() => choose(p)}>
              <Avatar name={p.name} color={p.avatar_color} size="lg" />
              <span style={{ fontWeight: 600 }}>{p.name}</span>
            </button>
            <div className="row" style={{ justifyContent: "center" }}>
              {p.is_kids && <span className="tag accent">Trẻ em</span>}
              {p.is_primary && <span className="tag">Chính</span>}
              {p.is_current && <span className="tag good">Đang dùng</span>}
            </div>
            {managing && !p.is_primary && !p.is_current && (
              <button className="btn sm danger" onClick={() => remove(p)}><Icon name="trash" size={14} /> Xóa</button>
            )}
          </div>
        ))}
        {profiles.length < 5 && (
          <button className="profile-tile" onClick={() => setEditing("new")}>
            <span className="add"><Icon name="plus" size={30} /></span>
            <span>Thêm hồ sơ</span>
          </button>
        )}
      </div>
      <div className="row" style={{ justifyContent: "center" }}>
        <button className="btn ghost" onClick={() => setManaging(!managing)}>{managing ? "Xong" : "Quản lý hồ sơ"}</button>
      </div>
      {editing && (
        <ProfileForm title={editing === "new" ? "Thêm hồ sơ" : "Sửa hồ sơ"} onClose={() => setEditing(null)} onSave={save}
          canBeKids={editing === "new" || !editing.is_primary}
          initial={editing === "new" ? { name: "", is_kids: false, avatar_color: "emerald" }
            : { name: editing.name, is_kids: editing.is_kids, avatar_color: editing.avatar_color }} />
      )}
    </div>
  );
}
