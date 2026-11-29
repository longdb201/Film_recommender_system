import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api, getToken, setToken } from "./api.js";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(Boolean(getToken()));

  const refresh = useCallback(async () => {
    if (!getToken()) {
      setUser(null);
      setLoading(false);
      return null;
    }
    try {
      const me = await api("/auth/me");
      setUser(me);
      return me;
    } catch {
      setUser(null);
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const login = async (email, password) => {
    const data = await api("/auth/login", { method: "POST", body: { email, password } });
    setToken(data.access_token);
    return refresh();
  };

  const register = async (form) => {
    await api("/auth/register", { method: "POST", body: form });
    return login(form.email, form.password);
  };

  const switchProfile = async (profileId) => {
    const data = await api(`/auth/profiles/${profileId}/switch`, { method: "POST" });
    setToken(data.access_token);
    return refresh();
  };

  const logout = () => {
    setToken(null);
    setUser(null);
  };

  const isAdmin = user?.role === "ADMIN" && !user?.profile?.is_kids;
  const isKids = Boolean(user?.profile?.is_kids);

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout, refresh, switchProfile, isAdmin, isKids }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
