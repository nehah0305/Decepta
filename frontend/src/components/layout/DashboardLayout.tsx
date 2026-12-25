// What: This file implements the DashboardLayout module in frontend/src/components/layout/DashboardLayout.tsx.
// How: Renders the workspace shell with live Cmd/Ctrl+K search, backend health status badge, and notification popover.
// Input: Auth, detection history, and route outlet.
// Output: Main workspace chrome and responsive content region.

import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, Outlet, useNavigate } from 'react-router-dom'
import { Bell, Search, FileText, ArrowUpRight, CheckCircle2, AlertTriangle } from 'lucide-react'
import { useAuth } from '../../hooks/useAuth'
import { useDetection } from '../../hooks/useDetection'
import { formatDate } from '../../data/mockData'
import { MobileNav } from './MobileNav'
import { Sidebar } from './Sidebar'

interface HealthStatus {
  online: boolean
  device: string
  gpuName?: string | null
}

export const DashboardLayout = () => {
  const { user } = useAuth()
  const { detections } = useDetection()
  const navigate = useNavigate()

  const [searchQuery, setSearchQuery] = useState('')
  const [searchFocused, setSearchFocused] = useState(false)
  const [notificationsOpen, setNotificationsOpen] = useState(false)
  const [health, setHealth] = useState<HealthStatus>({ online: false, device: 'checking' })

  const searchInputRef = useRef<HTMLInputElement | null>(null)
  const searchContainerRef = useRef<HTMLDivElement | null>(null)
  const bellContainerRef = useRef<HTMLDivElement | null>(null)

  // Fetch real backend health once on mount
  useEffect(() => {
    let mounted = true
    const checkHealth = async () => {
      try {
        const res = await fetch('/api/health')
        if (!res.ok) throw new Error('Health check failed')
        const data = await res.json()
        if (mounted) {
          setHealth({
            online: data?.status === 'ready',
            device: data?.device || 'cpu',
            gpuName: data?.gpuName || null,
          })
        }
      } catch {
        if (mounted) {
          setHealth({ online: false, device: 'offline' })
        }
      }
    }
    void checkHealth()
    return () => {
      mounted = false
    }
  }, [])

  // Keyboard shortcut Ctrl+K / Cmd+K
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        searchInputRef.current?.focus()
        setSearchFocused(true)
      } else if (event.key === 'Escape') {
        setSearchFocused(false)
        setNotificationsOpen(false)
        searchInputRef.current?.blur()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  // Close popovers on outside click
  useEffect(() => {
    const onMouseDown = (event: MouseEvent) => {
      const target = event.target as Node
      if (searchContainerRef.current && !searchContainerRef.current.contains(target)) {
        setSearchFocused(false)
      }
      if (bellContainerRef.current && !bellContainerRef.current.contains(target)) {
        setNotificationsOpen(false)
      }
    }
    document.addEventListener('mousedown', onMouseDown)
    return () => document.removeEventListener('mousedown', onMouseDown)
  }, [])

  const quickMatches = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return detections.slice(0, 4)
    return detections
      .filter(
        (d) =>
          d.fileName.toLowerCase().includes(q) ||
          d.id.toLowerCase().includes(q) ||
          d.verdict.toLowerCase().includes(q),
      )
      .slice(0, 5)
  }, [detections, searchQuery])

  return (
    <div className="min-h-screen bg-brand-bg text-brand-text">
      <div className="flex min-h-screen">
        <Sidebar />

        <div className="flex-1 flex flex-col min-w-0">
          <MobileNav />

          {/* Clean Top Header Bar */}
          <header className="hidden lg:flex items-center justify-between h-16 px-8 border-b border-brand-border bg-brand-surface/85 backdrop-blur-md sticky top-0 z-30">
            {/* Interactive Search */}
            <div ref={searchContainerRef} className="relative flex items-center gap-2.5">
              <div className="relative w-80">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-brand-muted" />
                <input
                  ref={searchInputRef}
                  type="text"
                  value={searchQuery}
                  onFocus={() => setSearchFocused(true)}
                  onChange={(event) => {
                    setSearchQuery(event.target.value)
                    setSearchFocused(true)
                  }}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' && quickMatches.length > 0) {
                      navigate(`/analysis/${quickMatches[0].id}`)
                      setSearchFocused(false)
                    }
                  }}
                  placeholder="Search audits by filename, verdict, or ID..."
                  className="w-full rounded-xl border border-brand-border bg-brand-card py-1.5 pl-9 pr-14 text-xs text-brand-text placeholder:text-brand-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-brand-bright/60"
                />
                <kbd className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 rounded border border-brand-border bg-brand-surface px-1.5 py-0.5 text-[10px] font-mono text-brand-muted">
                  Ctrl K
                </kbd>
              </div>

              {searchFocused ? (
                <div className="absolute left-0 top-11 w-96 rounded-xl border border-brand-border bg-brand-card p-2 shadow-2xl z-50">
                  <p className="px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-brand-muted">
                    {searchQuery ? 'Matching Audit Records' : 'Recent Audits'}
                  </p>
                  {quickMatches.length > 0 ? (
                    <div className="space-y-1 mt-1">
                      {quickMatches.map((item) => (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => {
                            navigate(`/analysis/${item.id}`)
                            setSearchFocused(false)
                          }}
                          className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-xs hover:bg-white/[0.06] transition-colors"
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <FileText className="h-3.5 w-3.5 shrink-0 text-brand-muted" />
                            <span className="truncate font-medium text-brand-text">{item.fileName}</span>
                          </div>
                          <span
                            className={`shrink-0 font-mono text-[10px] font-semibold ${
                              item.verdict === 'DEEPFAKE' ? 'text-rose-400' : 'text-emerald-400'
                            }`}
                          >
                            {item.verdict} ({item.confidence}%)
                          </span>
                        </button>
                      ))}
                    </div>
                  ) : (
                    <p className="px-2.5 py-3 text-xs text-brand-muted">No matching records found.</p>
                  )}
                  <div className="mt-1.5 border-t border-brand-border pt-1.5 flex items-center justify-between px-2 py-1 text-[11px] text-brand-subtle">
                    <Link
                      to="/history"
                      onClick={() => setSearchFocused(false)}
                      className="inline-flex items-center gap-1 hover:text-brand-text"
                    >
                      Open full history <ArrowUpRight className="h-3 w-3" />
                    </Link>
                    <Link
                      to="/models"
                      onClick={() => setSearchFocused(false)}
                      className="inline-flex items-center gap-1 hover:text-brand-text"
                    >
                      Model benchmarks <ArrowUpRight className="h-3 w-3" />
                    </Link>
                  </div>
                </div>
              ) : null}
            </div>

            {/* Right Status & Notifications */}
            <div className="flex items-center gap-3.5">
              <div
                title={
                  health.online
                    ? `Live FastAPI backend connected (${health.gpuName || health.device.toUpperCase()})`
                    : 'Backend offline — running in deterministic client demo fallback mode'
                }
                className={`flex items-center gap-2 px-3 py-1 rounded-full border text-xs font-medium ${
                  health.online
                    ? 'bg-emerald-500/10 border-emerald-500/25 text-emerald-300'
                    : 'bg-amber-500/10 border-amber-500/25 text-amber-300'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    health.online ? 'bg-emerald-400' : 'bg-amber-400'
                  }`}
                />
                <span>
                  {health.online
                    ? `API Ready (${health.device.toUpperCase()})`
                    : health.device === 'checking'
                    ? 'Checking API...'
                    : 'Offline Demo Mode'}
                </span>
              </div>

              <div ref={bellContainerRef} className="relative">
                <button
                  type="button"
                  title="Recent Audit Notifications"
                  aria-label="Notifications"
                  onClick={() => setNotificationsOpen((prev) => !prev)}
                  className="relative p-2 rounded-xl text-brand-subtle hover:text-brand-text hover:bg-white/[0.06] transition-colors"
                >
                  <Bell className="h-4 w-4" />
                  {detections.length > 0 ? (
                    <span className="absolute top-1.5 right-1.5 h-1.5 w-1.5 rounded-full bg-brand-bright" />
                  ) : null}
                </button>

                {notificationsOpen ? (
                  <div className="absolute right-0 top-11 w-80 rounded-xl border border-brand-border bg-brand-card p-3 shadow-2xl z-50 space-y-2.5">
                    <div className="flex items-center justify-between border-b border-brand-border pb-2">
                      <span className="text-xs font-semibold text-brand-text">Recent Activity</span>
                      <span className="text-[11px] text-brand-muted">{detections.length} audits</span>
                    </div>
                    {detections.slice(0, 3).map((item) => (
                      <Link
                        key={item.id}
                        to={`/analysis/${item.id}`}
                        onClick={() => setNotificationsOpen(false)}
                        className="flex items-start gap-2.5 rounded-lg p-2 hover:bg-white/[0.05] transition-colors"
                      >
                        {item.verdict === 'DEEPFAKE' ? (
                          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400 mt-0.5" />
                        ) : (
                          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400 mt-0.5" />
                        )}
                        <div className="min-w-0 flex-1">
                          <p className="text-xs font-medium text-brand-text truncate">{item.fileName}</p>
                          <p className="text-[11px] text-brand-muted">
                            {item.verdict} • {item.confidence}% • {formatDate(item.createdAt)}
                          </p>
                        </div>
                      </Link>
                    ))}
                    {detections.length === 0 ? (
                      <p className="text-xs text-brand-muted py-2 text-center">No recent scans recorded.</p>
                    ) : null}
                  </div>
                ) : null}
              </div>

              <div className="h-4 w-px bg-brand-border" />

              {user ? (
                <Link to="/user" className="flex items-center gap-2 hover:opacity-85 transition-opacity">
                  <div className="grid h-7 w-7 place-items-center rounded-lg border border-white/10 bg-brand-card2 text-xs font-semibold text-brand-text">
                    {user.name ? user.name.slice(0, 1).toUpperCase() : 'U'}
                  </div>
                  <span className="text-xs font-medium text-brand-text truncate max-w-[120px]">
                    {user.name}
                  </span>
                </Link>
              ) : null}
            </div>
          </header>

          <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-6xl w-full mx-auto">
            <Outlet />
          </main>
        </div>
      </div>
    </div>
  )
}
