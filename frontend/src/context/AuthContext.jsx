import { createContext, useEffect, useState } from 'react';
import { authService } from '../services/authService';

export const AuthContext = createContext(null);

const DEFAULT_ADMIN = {
  id: 0,
  username: 'admin',
  email: 'admin@safetyhelmet.local',
};

export function AuthProvider({ children }) {
  const [admin, setAdmin] = useState(DEFAULT_ADMIN);

  useEffect(() => {
    authService
      .me()
      .then((me) => {
        if (me) setAdmin(me);
      })
      .catch(() => {
        // Keep default local admin display name when backend is unreachable
      });
  }, []);

  return (
    <AuthContext.Provider
      value={{
        admin,
        loading: false,
        isAuthenticated: true,
        login: async () => ({ admin }),
        logout: async () => {},
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}
