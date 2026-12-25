// What: This file implements the Sidebar module in frontend/src/components/layout/Sidebar.tsx.
// How: Renders restrained navigation links, engine summary, and user footer.
// Input: Auth state from useAuth.
// Output: Sticky desktop sidebar navigation panel.

import { Cpu, LogOut, ShieldCheck } from 'lucide-react'
import { Link, NavLink, useNavigate } from 'react-router-dom'
import { useAuth } from '../../hooks/useAuth'
import { primaryNav, secondaryNav } from './navItems'

const itemClass = ({ isActive }: { isActive: boolean }) =>
  `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-colors ${
    isActive
      ? 'bg-white/[0.07] text-brand-text border border-white/10'
      : 'text-brand-subtle hover:bg-white/[0.04] hover:text-brand-text border border-transparent'
  }`

export const Sidebar = () => {
  const { user, logout } = useAuth()
  const navigate = useNavigate()

  return (
    <aside className="sticky top-0 hidden h-screen w-[252px] shrink-0 flex-col justify-between overflow-y-auto border-r border-brand-border bg-brand-surface p-5 lg:flex z-40">
      <div className="space-y-7">
        {/* Brand Header */}
        <Link to="/detect" className="flex items-center gap-3 px-2 py-1 group">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-teal-500/30 bg-teal-500/15 text-brand-bright">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-display text-lg font-bold tracking-tight text-brand-text">Decepta</h1>
            <p className="text-[11px] font-medium text-brand-muted">Multimodal Forensics</p>
          </div>
        </Link>

        {/* Primary Navigation */}
        <div className="space-y-1.5">
          <p className="px-2.5 text-[11px] font-semibold uppercase tracking-wider text-brand-muted">
            Workspace
          </p>
          <nav className="space-y-1">
            {primaryNav.map(({ label, to, icon: Icon }) => (
              <NavLink key={label} to={to} className={itemClass}>
                <Icon className="h-4 w-4 shrink-0" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>

        {/* Secondary Navigation */}
        <div className="space-y-1.5">
          <p className="px-2.5 text-[11px] font-semibold uppercase tracking-wider text-brand-muted">
            Account
          </p>
          <nav className="space-y-1">
            {secondaryNav.map(({ label, to, icon: Icon }) => (
              <NavLink key={label} to={to} className={itemClass}>
                <Icon className="h-4 w-4 shrink-0" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>
      </div>

      <div className="space-y-3 pt-6">
        {/* Compact Engine Summary Card */}
        <div className="rounded-xl border border-brand-border bg-brand-card p-3.5 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-brand-subtle">Dual-Branch Engine</span>
            <Cpu className="h-3.5 w-3.5 text-brand-bright" />
          </div>
          <p className="text-xs font-medium text-brand-text truncate">ResNet-50 + Acoustic</p>
          <div className="flex items-center justify-between text-[11px] text-brand-muted">
            <span>Validation AUC</span>
            <span className="font-mono text-brand-bright font-medium">95.03% / 97.23%</span>
          </div>
        </div>

        {/* User Account Footer */}
        {user ? (
          <div className="flex items-center justify-between gap-2.5 rounded-xl border border-brand-border bg-brand-card/70 p-2.5">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="grid h-8 w-8 shrink-0 place-items-center rounded-lg border border-white/10 bg-brand-card2 text-xs font-semibold text-brand-text">
                {user.name ? user.name.slice(0, 1).toUpperCase() : 'U'}
              </div>
              <div className="min-w-0">
                <p className="text-xs font-medium text-brand-text truncate">{user.name}</p>
                <p className="text-[11px] text-brand-muted truncate">{user.email}</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => {
                logout()
                navigate('/login')
              }}
              title="Sign Out"
              aria-label="Sign Out"
              className="p-1.5 rounded-lg text-brand-muted hover:text-rose-400 hover:bg-rose-500/10 transition-colors shrink-0"
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        ) : (
          <Link to="/login" className="block">
            <button
              type="button"
              className="w-full py-2 px-4 rounded-xl font-medium text-xs bg-brand-card2 text-brand-text border border-brand-border hover:bg-white/[0.08] transition-colors"
            >
              Sign In
            </button>
          </Link>
        )}
      </div>
    </aside>
  )
}
