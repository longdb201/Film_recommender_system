import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, fmtDate, timeAgo } from "../api.js";
import { Icon } from "../components/Icon.jsx";
import { Empty, Spinner } from "../ui.jsx";

const KIND_ICON = { WELCOME: "smile", NEW_MOVIE: "film", PERSONALIZED: "sparkle", REVIEW_MODERATED: "shield", SYSTEM: "info" };

export default function NotificationsPage() {
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const load = useCallback(() => api("/notifications", { params: { limit: 100 } }).then(setData), []);
  useEffect(() => { load(); }, [load]);
  const readAll = async () => { await api("/notifications/read", { method: "POST", body: {} }); load(); };
  const open = async (n) => {
    if (!n.is_read) await api("/notifications/read", { method: "POST", body: { ids: [n.notification_id] } });
    if (n.link) navigate(n.link); else load();
  };
  if (!data) return <Spinner />;
  return (
    <div className="stack" style={{ maxWidth: 820, margin: "0 auto" }}>
      <div className="page-head">
        <div>
          <h1><Icon name="bell" size={26} /> Thông báo</h1>
          <p>{data.unread} thông báo chưa đọc</p>
        </div>
        {data.unread > 0 && <button className="btn ghost" onClick={readAll}><Icon name="check" size={16} /> Đánh dấu tất cả đã đọc</button>}
      </div>
      {data.items.length === 0 ? <Empty icon="bell" title="Chưa có thông báo nào" /> : (
        <div className="stack" style={{ gap: 10 }}>
          {data.items.map((n) => (
            <button key={n.notification_id} className="card row" onClick={() => open(n)}
              style={{ textAlign: "left", cursor: "pointer", alignItems: "flex-start", borderColor: n.is_read ? "var(--border)" : "var(--accent)" }}>
              <span className="avatar" style={{ background: "var(--accent-soft)", color: "var(--accent)" }}>
                <Icon name={KIND_ICON[n.kind] || "info"} size={18} />
              </span>
              <span className="grow" style={{ display: "grid", gap: 4 }}>
                <b>{n.title}</b>
                {n.body && <span className="text-2 small">{n.body}</span>}
                <span className="tiny muted" title={fmtDate(n.created_at, true)}>{timeAgo(n.created_at)}</span>
              </span>
              {!n.is_read && <span className="tag accent">Mới</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
