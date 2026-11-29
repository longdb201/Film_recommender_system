import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import { Icon } from "../components/Icon.jsx";
import { Poster } from "../components/Poster.jsx";

function Art() {
  const [movies, setMovies] = useState([]);
  useEffect(() => { api("/charts/top_rated", { params: { limit: 24 } }).then((d) => setMovies(d.items)).catch(() => {}); }, []);
  return (
    <div className="auth-art" aria-hidden="true">
      {movies.map((m) => <Poster key={m.movie_id} movie={m} />)}
    </div>
  );
}

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [form, setForm] = useState({ email: "", password: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await login(form.email, form.password);
      const profiles = await api("/auth/profiles");
      navigate(profiles.length > 1 ? "/profiles" : location.state?.from || "/");
    } catch {
      setError("Email hoặc mật khẩu không đúng, hoặc tài khoản đã bị khóa.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth-wrap">
      <Art />
      <form className="auth-form" onSubmit={submit}>
        <span className="brand-mark" style={{ width: 46, height: 46 }}><Icon name="film" size={24} /></span>
        <div>
          <h1>Chào mừng trở lại</h1>
          <p className="muted" style={{ marginTop: 6 }}>Đăng nhập để tiếp tục với danh sách gợi ý của bạn.</p>
        </div>
        <label className="field">Email<input className="input" type="email" required autoComplete="email" value={form.email}
          onChange={(e) => setForm({ ...form, email: e.target.value })} /></label>
        <label className="field">Mật khẩu<input className="input" type="password" required autoComplete="current-password" value={form.password}
          onChange={(e) => setForm({ ...form, password: e.target.value })} /></label>
        {error && <div className="notice error">{error}</div>}
        <button className="btn primary lg" type="submit" disabled={busy}>{busy ? "Đang đăng nhập…" : "Đăng nhập"}</button>
        <p className="muted small">Chưa có tài khoản? <Link to="/register" style={{ color: "var(--accent)", fontWeight: 600 }}>Đăng ký ngay</Link></p>
      </form>
    </div>
  );
}

export function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();
  const [form, setForm] = useState({ email: "", password: "", display_name: "" });
  const [step, setStep] = useState(1);
  const [genres, setGenres] = useState([]);
  const [selected, setSelected] = useState([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => { api("/genres").then(setGenres).catch(() => {}); }, []);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await register(form);
      setStep(2);
    } catch (err) {
      setError(err.status === 422 ? "Mật khẩu cần ít nhất 8 ký tự." : err.message);
    } finally {
      setBusy(false);
    }
  };
  const finish = async () => {
    setBusy(true);
    try {
      if (selected.length) await api("/users/me/genre-preferences", { method: "PUT", body: { genre_ids: selected } });
    } finally {
      navigate("/");
    }
  };

  return (
    <div className="auth-wrap">
      <Art />
      {step === 1 ? (
        <form className="auth-form" onSubmit={submit}>
          <span className="brand-mark" style={{ width: 46, height: 46 }}><Icon name="film" size={24} /></span>
          <div>
            <h1>Tạo tài khoản</h1>
            <p className="muted" style={{ marginTop: 6 }}>Miễn phí. Mỗi tài khoản có tối đa 5 hồ sơ, kể cả hồ sơ trẻ em.</p>
          </div>
          <label className="field">Tên hiển thị<input className="input" value={form.display_name} maxLength={120}
            onChange={(e) => setForm({ ...form, display_name: e.target.value })} /></label>
          <label className="field">Email<input className="input" type="email" required autoComplete="email" value={form.email}
            onChange={(e) => setForm({ ...form, email: e.target.value })} /></label>
          <label className="field">Mật khẩu (tối thiểu 8 ký tự)<input className="input" type="password" required minLength={8}
            autoComplete="new-password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} /></label>
          {error && <div className="notice error">{error}</div>}
          <button className="btn primary lg" type="submit" disabled={busy}>{busy ? "Đang tạo…" : "Tiếp tục"}</button>
          <p className="muted small">Đã có tài khoản? <Link to="/login" style={{ color: "var(--accent)", fontWeight: 600 }}>Đăng nhập</Link></p>
        </form>
      ) : (
        <div className="auth-form">
          <div>
            <span className="kicker" style={{ color: "var(--accent)" }}>Bước 2 / 2</span>
            <h1 style={{ marginTop: 6 }}>Bạn thích thể loại nào?</h1>
            <p className="muted" style={{ marginTop: 6 }}>
              Không bắt buộc. Lựa chọn giúp danh sách đầu tiên hợp gu hơn; thể loại bạn không chọn vẫn có thể được gợi ý để khám phá.
            </p>
          </div>
          <div className="chips">
            {genres.map((g) => (
              <button key={g.genre_id} className={selected.includes(g.genre_id) ? "chip on" : "chip"}
                onClick={() => setSelected((s) => (s.includes(g.genre_id) ? s.filter((x) => x !== g.genre_id) : [...s, g.genre_id]))}>
                {g.name}
              </button>
            ))}
          </div>
          <button className="btn primary lg" onClick={finish} disabled={busy}>
            {selected.length ? `Lưu ${selected.length} thể loại và bắt đầu` : "Bỏ qua và bắt đầu"}
          </button>
        </div>
      )}
    </div>
  );
}
