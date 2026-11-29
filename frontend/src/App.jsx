import { useEffect } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import { useAuth } from "./auth.jsx";
import { Header } from "./components/Header.jsx";
import { SearchBox } from "./components/SearchBox.jsx";
import AdminLayout from "./pages/admin/AdminLayout.jsx";
import ChartsPage from "./pages/ChartsPage.jsx";
import { CollectionDetailPage, CollectionsPage, ThemePage } from "./pages/CollectionsPage.jsx";
import ExplorePage from "./pages/ExplorePage.jsx";
import HomePage from "./pages/HomePage.jsx";
import LibraryPage from "./pages/LibraryPage.jsx";
import { LoginPage, RegisterPage } from "./pages/AuthPages.jsx";
import MovieDetailPage from "./pages/MovieDetailPage.jsx";
import NotificationsPage from "./pages/NotificationsPage.jsx";
import ProfilesPage from "./pages/ProfilesPage.jsx";
import StatsPage from "./pages/StatsPage.jsx";
import { Spinner } from "./ui.jsx";

function RequireAuth({ children, admin = false }) {
  const { user, loading, isAdmin } = useAuth();
  const location = useLocation();
  if (loading) return <Spinner />;
  if (!user) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  if (admin && !isAdmin) return <Navigate to="/" replace />;
  return children;
}

function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => { window.scrollTo(0, 0); }, [pathname]);
  return null;
}

export default function App() {
  return (
    <div className="app">
      <ScrollToTop />
      <Header />
      <main className="page">
        <div className="container">
          <SearchBox className="mobile" />
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/explore" element={<ExplorePage />} />
            <Route path="/charts" element={<ChartsPage />} />
            <Route path="/charts/:chartKey" element={<ChartsPage />} />
            <Route path="/collections" element={<CollectionsPage />} />
            <Route path="/collections/theme/:themeKey" element={<ThemePage />} />
            <Route path="/collections/:collectionId" element={<CollectionDetailPage />} />
            <Route path="/movies/:movieId" element={<MovieDetailPage />} />
            <Route path="/library" element={<RequireAuth><LibraryPage /></RequireAuth>} />
            <Route path="/library/:tab" element={<RequireAuth><LibraryPage /></RequireAuth>} />
            <Route path="/stats" element={<RequireAuth><StatsPage /></RequireAuth>} />
            <Route path="/stats/:tab" element={<RequireAuth><StatsPage /></RequireAuth>} />
            <Route path="/taste" element={<Navigate to="/stats/taste" replace />} />
            <Route path="/profiles" element={<RequireAuth><ProfilesPage /></RequireAuth>} />
            <Route path="/notifications" element={<RequireAuth><NotificationsPage /></RequireAuth>} />
            <Route path="/admin/*" element={<RequireAuth admin><AdminLayout /></RequireAuth>} />
            <Route path="/login" element={<LoginPage />} />
            <Route path="/register" element={<RegisterPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </div>
      </main>
      <footer className="footer">
        <div className="container row between">
          <span>Gợi Ý Phim · Two-Pool Session-aware Hybrid Recommendation · Dữ liệu MovieLens 1M</span>
          <span>Poster được tạo tự động theo thể loại khi phim chưa có ảnh</span>
        </div>
      </footer>
    </div>
  );
}
