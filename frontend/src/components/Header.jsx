import { useCallback, useEffect, useRef, useState } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import { api, AVATAR_COLORS, timeAgo } from "../api.js";
import { useAuth } from "../auth.jsx";
import { useTheme, useToast } from "../ui.jsx";
import { Icon } from "./Icon.jsx";
import { SearchBox } from "./SearchBox.jsx";

function useOutside(onClose) {
  const ref = useRef(null);
  useEffect(() => {
    const handler = (e) => { if (ref.current && !ref.current.contains(e.target)) onClose(); };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [onClose]);
  return ref;
}

export function Avatar({ name, color, size }) {
  return (
    <span className={`avatar ${size === "lg" ? "lg" : ""}`} style={{ background: AVATAR_COLORS[color] || AVATAR_COLORS.indigo }}>
      {(name || "?").trim().charAt(0).toUpperCase()}
    </span>
  );
}

function Notifications() {
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const [data, setData] = useState({ items: [], unread: 0 });
  const ref = useOutside(useCallback(() => setOpen(false), []));

  const load = useCallback(() => api("/notifications", { params: { limit: 8 } }).then(setData).catch(() => {}), []);
  useEffect(() => {
    load();
    const timer = setInterval(load, 60000);
    return () => clearInterval(timer);
  }, [load]);

  const toggle = async () => {
    const next = !open;
    setOpen(next);
    if (next) await load();
  };
  const readAll = async () => {
    await api("/notifications/read", { method: "POST", body: {} });
    load();
  };
  const openItem = async (n) => {
    if (!n.is_read) await api("/notifications/read", { method: "POST", body: { ids: [n.notification_id] } });
    setOpen(false);
    load();
    if (n.link) navigate(n.link);
  };

  return (
    <div className="dropdown" ref={ref}>
      <button className="icon-btn" onClick={toggle} aria-label={`Thông báo (${data.unread} chưa đọc)`}>
        <Icon name="bell" size={20} />
        {data.unread > 0 && <span className="dot">{data.unread > 9 ? "9+" : data.unread}</span>}
      </button>
      {open && (
        <div className="menu" style={{ width: 360 }}>
          <div className="row between" style={{ padding: "6px 10px" }}>
            <b>Thông báo</b>
            {data.unread > 0 && <button className="chart-toggle" onClick={readAll}>Đánh dấu đã đọc</button>}
          </div>
          {data.items.length === 0 && <div className="muted small" style={{ padding: 12 }}>Chưa có thông báo nào.</div>}
          {data.items.map((n) => (
            <button key={n.notification_id} className="menu-item" onClick={() => openItem(n)}
              style={{ alignItems: "flex-start", fontWeight: n.is_read ? 400 : 600 }}>
              <span style={{ width: 8, height: 8, borderRadius: 99, marginTop: 7, flex: "none",
                background: n.is_read ? "transparent" : "var(--accent)" }} />
              <span style={{ display: "grid", gap: 2 }}>
                <span style={{ color: "var(--text)" }}>{n.title}</span>
                {n.body && <span className="tiny muted" style={{ fontWeight: 400 }}>{n.body}</span>}
                <span className="tiny muted" style={{ fontWeight: 400 }}>{timeAgo(n.created_at)}</span>
              </span>
            </button>
          ))}
          <div className="menu-sep" />
          <Link to="/notifications" onClick={() => setOpen(false)}>Xem tất cả</Link>
        </div>
      )}
    </div>
  );
}

function ProfileMenu() {
  const { user, logout, isAdmin } = useAuth();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const ref = useOutside(useCallback(() => setOpen(false), []));
  const profile = user.profile || { name: user.display_name || user.email, avatar_color: "indigo" };
  const go = (path) => { setOpen(false); navigate(path); };
  return (
    <div className="dropdown" ref={ref}>
      <button className="icon-btn" onClick={() => setOpen(!open)} aria-label="Tài khoản">
        <Avatar name={profile.name} color={profile.avatar_color} />
      </button>
      {open && (
        <div className="menu">
          <div className="row" style={{ padding: "8px 10px" }}>
            <Avatar name={profile.name} color={profile.avatar_color} />
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 700 }}>{profile.name} {profile.is_kids && <span className="tag accent">Trẻ em</span>}</div>
              <div className="tiny muted">{user.email}</div>
            </div>
          </div>
          <div className="menu-sep" />
          <button className="menu-item" onClick={() => go("/profiles")}><Icon name="users" size={17} /> Đổi hồ sơ</button>
          <button className="menu-item" onClick={() => go("/stats")}><Icon name="chart" size={17} /> Thống kê của tôi</button>
          <button className="menu-item" onClick={() => go("/stats/taste")}><Icon name="sparkle" size={17} /> Gu phim của tôi</button>
          <button className="menu-item" onClick={() => go("/library")}><Icon name="folder" size={17} /> Thư viện</button>
          <button className="menu-item" onClick={() => go("/notifications")}><Icon name="bell" size={17} /> Thông báo</button>
          {isAdmin && <button className="menu-item" onClick={() => go("/admin")}><Icon name="shield" size={17} /> Quản trị</button>}
          <div className="menu-sep" />
          <button className="menu-item" onClick={() => { setOpen(false); logout(); navigate("/"); }}>
            <Icon name="logout" size={17} /> Đăng xuất
          </button>
        </div>
      )}
    </div>
  );
}

export function Header() {
  const { user } = useAuth();
  const toast = useToast();
  const navigate = useNavigate();
  const location = useLocation();
  const [theme, toggleTheme] = useTheme();
  const [navOpen, setNavOpen] = useState(false);

  useEffect(() => { setNavOpen(false); }, [location.pathname]);

  const surprise = async () => {
    try {
      const pick = await api("/recommendations/surprise");
      toast(`🎲 ${pick.reason}: ${pick.movie.display_title}`, "good");
      navigate(`/movies/${pick.movie.movie_id}`);
    } catch (err) {
      toast(err.message, "error");
    }
  };

  return (
    <header className="header">
      <div className="container">
        <button className="icon-btn menu-toggle" onClick={() => setNavOpen(!navOpen)} aria-label="Menu"><Icon name="menu" /></button>
        <Link to="/" className="brand">
          <span className="brand-mark"><Icon name="film" size={18} /></span>
          <span>Gợi Ý Phim</span>
        </Link>
        <nav className={navOpen ? "nav open" : "nav"} aria-label="Điều hướng chính">
          <NavLink to="/" end>Trang chủ</NavLink>
          <NavLink to="/explore">Khám phá</NavLink>
          <NavLink to="/charts">Bảng xếp hạng</NavLink>
          <NavLink to="/collections">Bộ sưu tập</NavLink>
          {user && <NavLink to="/library">Thư viện</NavLink>}
          {user && <NavLink to="/stats">Thống kê</NavLink>}
        </nav>
        <SearchBox />
        <div className="header-actions">
          <button className="icon-btn" onClick={surprise} title="Chọn giúp tôi một phim" aria-label="Gợi ý ngẫu nhiên">
            <Icon name="shuffle" size={19} />
          </button>
          <button className="icon-btn" onClick={toggleTheme} aria-label="Đổi giao diện sáng/tối"
            title={theme === "dark" ? "Giao diện sáng" : "Giao diện tối"}>
            <Icon name={theme === "dark" ? "sun" : "moon"} size={19} />
          </button>
          {user ? (
            <>
              <Notifications />
              <ProfileMenu />
            </>
          ) : (
            <>
              <Link to="/login" className="btn ghost sm">Đăng nhập</Link>
              <Link to="/register" className="btn primary sm">Đăng ký</Link>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
