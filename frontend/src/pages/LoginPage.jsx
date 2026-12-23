import { AlertCircle, Eye, EyeOff, HardHat, Lock, ShieldCheck, User } from 'lucide-react';
import { useState } from 'react';
import { Navigate, useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../hooks/useAuth';
import { extractApiError } from '../services/api';

export function LoginPage() {
  const { isAuthenticated, login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  if (isAuthenticated) {
    const target = location.state?.from?.pathname || '/dashboard';
    return <Navigate to={target} replace />;
  }

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError('');
    if (!username.trim() || !password) {
      setError('Please enter both username (or email) and password.');
      return;
    }
    setSubmitting(true);
    try {
      await login(username.trim(), password);
      const target = location.state?.from?.pathname || '/dashboard';
      navigate(target, { replace: true });
    } catch (err) {
      setError(extractApiError(err, 'Invalid credentials. Please try again.'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-slate-900">
      {/* Left branding panel */}
      <div className="relative lg:w-1/2 flex flex-col justify-between p-8 sm:p-12 lg:p-16 text-white overflow-hidden auth-grid-bg">
        <div className="absolute inset-0 bg-gradient-to-br from-slate-950/90 via-slate-900/70 to-orange-950/30 pointer-events-none" />
        <div className="absolute bottom-0 left-0 right-0 h-2 bg-orange-500 industrial-stripe" />

        <div className="relative z-10 flex items-center gap-3">
          <div className="h-11 w-11 rounded-xl bg-orange-500 flex items-center justify-center shadow-lg shadow-orange-500/25">
            <HardHat className="h-6 w-6 text-white" />
          </div>
          <div>
            <p className="text-lg font-extrabold tracking-tight">HelmetGuard</p>
            <p className="text-xs font-medium text-orange-400 uppercase tracking-widest">
              Industrial Safety Console
            </p>
          </div>
        </div>

        <div className="relative z-10 my-10 lg:my-0 max-w-lg">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-orange-500/15 border border-orange-500/30 px-3 py-1 text-xs font-semibold text-orange-300 mb-5">
            <ShieldCheck className="h-3.5 w-3.5" />
            YOLOv8 Computer Vision & Deep Learning
          </span>
          <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight leading-tight">
            Safety Helmet Detection and Monitoring System
          </h1>
          <p className="mt-4 text-sm sm:text-base text-slate-300 leading-relaxed">
            Automated PPE compliance monitoring across uploaded images, site videos, and live
            camera feeds. Track violations, review safety alerts, and generate real-time
            compliance reports.
          </p>

          <div className="mt-8 grid grid-cols-3 gap-4 border-t border-slate-700/80 pt-6">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Detection
              </p>
              <p className="mt-1 text-sm font-bold text-white">Image • Video • Live</p>
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Engine
              </p>
              <p className="mt-1 text-sm font-bold text-emerald-400">YOLOv8 + OpenCV</p>
            </div>
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Storage
              </p>
              <p className="mt-1 text-sm font-bold text-orange-400">MySQL + ORM</p>
            </div>
          </div>
        </div>

        <p className="relative z-10 text-xs text-slate-500">
          Authorized safety administrators only. All access is protected by JWT authentication.
        </p>
      </div>

      {/* Right sign-in panel */}
      <div className="flex-1 flex items-center justify-center p-6 sm:p-10 bg-slate-100">
        <div className="w-full max-w-md bg-white rounded-2xl border border-slate-200 shadow-xl p-8">
          <div className="mb-7">
            <h2 className="text-2xl font-bold text-slate-900">Administrator Login</h2>
            <p className="mt-1.5 text-sm text-slate-500">
              Sign in to access the monitoring dashboard and detection tools.
            </p>
          </div>

          {error && (
            <div className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 flex items-start gap-2.5 text-red-800 text-sm">
              <AlertCircle className="h-5 w-5 text-red-600 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-5" noValidate>
            <div>
              <label
                htmlFor="login-username"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-600 mb-1.5"
              >
                Username or Email
              </label>
              <div className="relative">
                <User className="h-4 w-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  id="login-username"
                  name="username"
                  type="text"
                  autoComplete="username"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="Enter admin username or email"
                  className="w-full pl-10 pr-4 py-2.5 rounded-lg border border-slate-300 bg-white text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-orange-500 focus:border-orange-500 transition-shadow"
                  required
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="login-password"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-600 mb-1.5"
              >
                Password
              </label>
              <div className="relative">
                <Lock className="h-4 w-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  id="login-password"
                  name="password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="current-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter password"
                  className="w-full pl-10 pr-11 py-2.5 rounded-lg border border-slate-300 bg-white text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-orange-500 focus:border-orange-500 transition-shadow"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-700 cursor-pointer"
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="w-full py-2.5 px-4 rounded-lg bg-orange-500 hover:bg-orange-600 disabled:opacity-60 text-white text-sm font-bold shadow-md shadow-orange-500/20 transition-all cursor-pointer"
            >
              {submitting ? 'Signing In...' : 'Sign In to Dashboard'}
            </button>
          </form>

          <div className="mt-6 pt-5 border-t border-slate-100 flex items-center justify-center gap-2 text-xs text-slate-400">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            <span>Helmet Box: Green</span>
            <span className="mx-1">•</span>
            <span className="h-2 w-2 rounded-full bg-red-500" />
            <span>No-Helmet Box: Red</span>
          </div>
        </div>
      </div>
    </div>
  );
}
