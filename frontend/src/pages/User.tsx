// What: This file implements the User module in frontend/src/pages/User.tsx.
// How: Allows editing local analyst profile info and displays live session scan statistics.
// Input: AuthUser state from useAuth and scan history from useDetection.
// Output: Researcher profile management view.

import { Award, LogOut, Save, User as UserIcon } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Button } from '../components/ui/Button'
import { Input } from '../components/ui/Input'
import { STORAGE_KEYS, getSafeStorageItem } from '../data/mockData'
import { useAuth } from '../hooks/useAuth'
import { useDetection } from '../hooks/useDetection'
import { useToast } from '../hooks/useToast'
import type { AuthUser } from '../types'

export const User = () => {
  const navigate = useNavigate()
  const { user, logout, updateProfile } = useAuth()
  const { detections } = useDetection()
  const { showToast } = useToast()
  const [saving, setSaving] = useState(false)

  const [profile, setProfile] = useState<AuthUser | null>(() => {
    try {
      const stored = getSafeStorageItem('profile')
      if (stored) {
        return JSON.parse(stored) as AuthUser
      }
    } catch {
      // ignore
    }
    return user
  })

  if (!profile) {
    return null
  }

  const save = async () => {
    setSaving(true)
    await new Promise((resolve) => window.setTimeout(resolve, 250))
    try {
      localStorage.setItem(STORAGE_KEYS.profile, JSON.stringify(profile))
    } catch {
      // ignore
    }
    updateProfile(profile)
    setSaving(false)
    showToast({ title: 'Profile updated', variant: 'success' })
  }

  return (
    <div className="space-y-6 animate-fade-in">
      <header className="space-y-1.5">
        <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
          Account &amp; Credentials
        </p>
        <h1 className="text-2xl sm:text-3xl font-display font-bold text-slate-900">
          Analyst Profile
        </h1>
        <p className="text-sm text-slate-600">
          Manage your session identity and view forensic audit counts.
        </p>
      </header>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 sm:p-7 shadow-xs">
        <div className="grid gap-8 lg:grid-cols-[220px_1fr]">
          <div className="flex flex-col items-center justify-center space-y-3 text-center">
            <div className="relative">
              <div className="grid h-36 w-36 place-items-center rounded-2xl border border-indigo-200 bg-indigo-50 text-5xl font-display font-bold text-indigo-700">
                {profile.name ? profile.name.slice(0, 1).toUpperCase() : 'U'}
              </div>
              <div className="absolute -bottom-2 -right-2 h-10 w-10 rounded-xl bg-white border border-slate-200 shadow-xs grid place-items-center">
                <UserIcon className="h-5 w-5 text-indigo-600" />
              </div>
            </div>

            <div className="space-y-1 pt-1">
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-indigo-50 border border-indigo-200 text-indigo-700 text-xs font-medium">
                <Award className="h-3.5 w-3.5" /> Forensic Analyst
              </span>
              <p className="text-[11px] text-slate-500 font-mono">
                ID: {profile.id.slice(0, 12).toUpperCase()}
              </p>
            </div>
          </div>

          <div className="space-y-5">
            <div className="space-y-4">
              <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
                Account Information
              </p>
              <div className="grid gap-4 sm:grid-cols-2">
                <Input
                  label="Full Name"
                  value={profile.name}
                  onChange={(event) =>
                    setProfile((prev) => (prev ? { ...prev, name: event.target.value } : prev))
                  }
                />
                <Input
                  label="Email Address"
                  type="email"
                  value={profile.email}
                  onChange={(event) =>
                    setProfile((prev) => (prev ? { ...prev, email: event.target.value } : prev))
                  }
                />
              </div>
              <Input
                label="Username"
                value={profile.username}
                onChange={(event) =>
                  setProfile((prev) => (prev ? { ...prev, username: event.target.value } : prev))
                }
              />
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-200 space-y-0.5">
                <p className="text-[10px] uppercase font-semibold text-slate-500">Audits Logged</p>
                <p className="text-base font-mono font-bold text-indigo-600">
                  {detections.length} Scan{detections.length !== 1 ? 's' : ''}
                </p>
              </div>
              <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-200 space-y-0.5">
                <p className="text-[10px] uppercase font-semibold text-slate-500">Organization</p>
                <p className="text-sm font-semibold text-slate-900 truncate">Decepta Labs</p>
              </div>
              <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-200 space-y-0.5 col-span-2 sm:col-span-1">
                <p className="text-[10px] uppercase font-semibold text-slate-500">Access Mode</p>
                <p className="text-sm font-semibold text-emerald-700">Local Workspace</p>
              </div>
            </div>

            <div className="flex flex-wrap gap-3 pt-3 border-t border-slate-200">
              <Button
                type="button"
                onClick={save}
                disabled={saving}
                leftIcon={<Save className="h-4 w-4" />}
              >
                {saving ? 'Saving...' : 'Save Changes'}
              </Button>
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  logout()
                  navigate('/login')
                }}
                className="hover:bg-rose-50 hover:text-rose-700"
                leftIcon={<LogOut className="h-4 w-4" />}
              >
                Sign Out
              </Button>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
