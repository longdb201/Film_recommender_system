import { NavLink, Route, Routes } from "react-router-dom";
import { Icon } from "../../components/Icon.jsx";
import Dashboard from "./Dashboard.jsx";
import EngineAdmin from "./EngineAdmin.jsx";
import ExperimentsAdmin from "./ExperimentsAdmin.jsx";
import MoviesAdmin from "./MoviesAdmin.jsx";
import { CollectionsAdmin, ReviewsAdmin, UsersAdmin } from "./ModerationAdmin.jsx";

const LINKS = [
  ["", "chart", "Tổng quan"],
  ["movies", "film", "Kho phim (CMS)"],
  ["users", "users", "Người dùng"],
  ["reviews", "message", "Kiểm duyệt đánh giá"],
  ["collections", "layers", "Bộ sưu tập nổi bật"],
  ["engine", "database", "Hệ thống gợi ý"],
  ["experiments", "chart", "Thực nghiệm tham số"],
];

export default function AdminLayout() {
  return (
    <div className="admin-layout">
      <nav className="side-nav" aria-label="Quản trị">
        <div className="muted tiny" style={{ padding: "0 12px 8px", textTransform: "uppercase", letterSpacing: "0.08em" }}>Quản trị</div>
        {LINKS.map(([path, icon, label]) => (
          <NavLink key={path} to={`/admin${path ? `/${path}` : ""}`} end={path === ""}><Icon name={icon} size={18} /> {label}</NavLink>
        ))}
      </nav>
      <div style={{ minWidth: 0 }}>
        <Routes>
          <Route index element={<Dashboard />} />
          <Route path="movies" element={<MoviesAdmin />} />
          <Route path="users" element={<UsersAdmin />} />
          <Route path="reviews" element={<ReviewsAdmin />} />
          <Route path="collections" element={<CollectionsAdmin />} />
          <Route path="engine" element={<EngineAdmin />} />
          <Route path="experiments" element={<ExperimentsAdmin />} />
        </Routes>
      </div>
    </div>
  );
}
