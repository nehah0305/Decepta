// What: This file implements the Settings module in frontend/src/pages/Settings.tsx.
// How: Manages workspace preferences, live backend health diagnostics, and local audit archive export/reset.
// Input: Stored settings from localStorage and user actions.
// Output: Interactive settings and diagnostics page.

import { useState } from 'react'
import { Activity, Bell, Download, Monitor, Save, Shield, Sliders, Trash2 } from 'lucide-react'
import { Button } from '../components/ui/Button'
import { Input } from '../components/ui/Input'
import { Toggle } from '../components/ui/Toggle'
import { DEFAULT_SETTINGS, STORAGE_KEYS, getSafeStorageItem } from '../data/mockData'
import { useDetection } from '../hooks/useDetection'
import { useToast } from '../hooks/useToast'
import type { SettingsState } from '../types'

export const Settings = () => {
  const { showToast } = useToast()
  const { detections, clearDetections } = useDetection()
  const [saving, setSaving] = useState(false)
  const [healthText, setHealthText] = useState<string | null>(null)
  const [checkingHealth, setCheckingHealth] = useState(false)

  const [settings, setSettings] = useState<SettingsState>(() => {
    try {
      const stored = getSafeStorageItem('settings')
      if (stored) {
        return JSON.parse(stored) as SettingsState
      }
    } catch {
      // ignore
    }
    return DEFAULT_SETTINGS
  })

  const save = async () => {
    setSaving(true)
    await new Promise((resolve) => window.setTimeout(resolve, 250))
    try {
      localStorage.setItem(STORAGE_KEYS.settings, JSON.stringify(settings))
    } catch {
      // ignore
    }
    setSaving(false)
    showToast({ title: 'Preferences saved', variant: 'success' })
  }

  const checkBackend = async () => {
    setCheckingHealth(true)
    try {
      const res = await fetch('/api/health')
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()
      const ckpts = data?.checkpointsReady
      setHealthText(
        `Online (${(data?.device || 'cpu').toUpperCase()}) • Visual ckpt: ${
          ckpts?.visual ? 'Ready' : 'Missing'
        } • Acoustic ckpt: ${ckpts?.acoustic ? 'Ready' : 'Missing'}`,
      )
      showToast({ title: 'Backend connection verified', variant: 'success' })
    } catch {
      setHealthText('Backend unreachable on /api/health (offline demo fallback active).')
      showToast({ title: 'Backend offline', description: 'Start the FastAPI service on port 8000.', variant: 'info' })
    } finally {
      setCheckingHealth(false)
    }
  }

  const exportHistoryJson = () => {
    const blob = new Blob([JSON.stringify(detections, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `decepta_audit_archive_${new Date().toISOString().slice(0, 10)}.json`
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    window.setTimeout(() => URL.revokeObjectURL(url), 5000)
    showToast({ title: 'Audit archive exported', variant: 'success' })
  }

  return (
    <div className="space-y-6 animate-fade-in">
      <header className="space-y-1.5">
        <p className="text-xs font-semibold uppercase tracking-wider text-brand-bright">
          System Control &amp; Preferences
        </p>
        <h1 className="text-2xl sm:text-3xl font-display font-bold text-brand-text">Settings</h1>
        <p className="text-sm text-brand-subtle">
          Configure detection defaults, diagnostics, and local audit data.
        </p>
      </header>

      <div className="grid gap-5 xl:grid-cols-2">
        {/* General Settings */}
        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5">
          <div className="flex items-center gap-3 border-b border-brand-border pb-4">
            <div className="p-2 rounded-xl bg-brand-surface border border-brand-border text-brand-bright">
              <Monitor className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-display font-semibold text-brand-text">Interface &amp; Locale</h2>
              <p className="text-xs text-brand-muted">General workspace preferences</p>
            </div>
          </div>

          <div className="space-y-4">
            <Input
              label="Workspace Label"
              value={settings.appName}
              onChange={(event) => setSettings((prev) => ({ ...prev, appName: event.target.value }))}
            />
            <label className="space-y-1.5 block">
              <span className="text-sm text-brand-subtle">Appearance</span>
              <select
                className="w-full rounded-xl border border-brand-border bg-brand-card2/70 px-3.5 py-2.5 text-sm text-brand-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-bright"
                value={settings.theme}
                onChange={(event) =>
                  setSettings((prev) => ({ ...prev, theme: event.target.value as SettingsState['theme'] }))
                }
              >
                <option value="dark">Forensic Slate Dark</option>
                <option value="system">System Default</option>
              </select>
            </label>
            <label className="space-y-1.5 block">
              <span className="text-sm text-brand-subtle">Language</span>
              <select
                className="w-full rounded-xl border border-brand-border bg-brand-card2/70 px-3.5 py-2.5 text-sm text-brand-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-bright"
                value={settings.language}
                onChange={(event) =>
                  setSettings((prev) => ({ ...prev, language: event.target.value as SettingsState['language'] }))
                }
              >
                <option value="en">English (US)</option>
                <option value="es">Spanish</option>
                <option value="de">German</option>
              </select>
            </label>
          </div>
        </div>

        {/* Detection Settings */}
        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5">
          <div className="flex items-center gap-3 border-b border-brand-border pb-4">
            <div className="p-2 rounded-xl bg-brand-surface border border-brand-border text-brand-bright">
              <Sliders className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-display font-semibold text-brand-text">Detection Pipeline</h2>
              <p className="text-xs text-brand-muted">Default modality and sensitivity parameters</p>
            </div>
          </div>

          <div className="space-y-4">
            <label className="space-y-1.5 block">
              <span className="text-sm text-brand-subtle">Default Analyzer Tab</span>
              <select
                className="w-full rounded-xl border border-brand-border bg-brand-card2/70 px-3.5 py-2.5 text-sm text-brand-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-bright"
                value={settings.defaultDetectionType}
                onChange={(event) =>
                  setSettings((prev) => ({
                    ...prev,
                    defaultDetectionType: event.target.value as SettingsState['defaultDetectionType'],
                  }))
                }
              >
                <option value="video">Video Clips (ResNet-50 + Acoustic)</option>
                <option value="audio">Audio Streams (Acoustic Transformer)</option>
              </select>
            </label>
            <Input
              label="Confidence Alert Threshold (%)"
              type="number"
              min={50}
              max={99}
              value={String(settings.confidenceThreshold)}
              onChange={(event) =>
                setSettings((prev) => ({ ...prev, confidenceThreshold: Number(event.target.value) }))
              }
            />
            <Toggle
              label="Automatic Pipeline Execution"
              checked={settings.autoProcessing}
              onChange={(checked) => setSettings((prev) => ({ ...prev, autoProcessing: checked }))}
            />
          </div>
        </div>

        {/* Audit Alerts */}
        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5">
          <div className="flex items-center gap-3 border-b border-brand-border pb-4">
            <div className="p-2 rounded-xl bg-brand-surface border border-brand-border text-brand-bright">
              <Bell className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-display font-semibold text-brand-text">Notifications</h2>
              <p className="text-xs text-brand-muted">Scan completion and reporting alerts</p>
            </div>
          </div>

          <div className="space-y-3">
            <Toggle
              label="Email Forensic Summaries"
              checked={settings.emailNotifications}
              onChange={(checked) => setSettings((prev) => ({ ...prev, emailNotifications: checked }))}
            />
            <Toggle
              label="Completion Toast Alerts"
              checked={settings.completionNotifications}
              onChange={(checked) => setSettings((prev) => ({ ...prev, completionNotifications: checked }))}
            />
          </div>
        </div>

        {/* Service Diagnostics & Archive */}
        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5">
          <div className="flex items-center gap-3 border-b border-brand-border pb-4">
            <div className="p-2 rounded-xl bg-brand-surface border border-brand-border text-brand-bright">
              <Shield className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-display font-semibold text-brand-text">
                Service Diagnostics &amp; Data
              </h2>
              <p className="text-xs text-brand-muted">Verify inference backend and manage session storage</p>
            </div>
          </div>

          <div className="space-y-3">
            <Button
              type="button"
              variant="secondary"
              fullWidth
              onClick={checkBackend}
              disabled={checkingHealth}
              leftIcon={<Activity className="h-4 w-4" />}
            >
              {checkingHealth ? 'Checking Backend...' : 'Test Inference API Health'}
            </Button>

            {healthText ? (
              <p className="rounded-xl border border-brand-border bg-brand-surface px-3.5 py-2.5 text-xs font-mono text-brand-subtle">
                {healthText}
              </p>
            ) : null}

            <div className="grid gap-3 sm:grid-cols-2">
              <Button
                type="button"
                variant="secondary"
                onClick={exportHistoryJson}
                leftIcon={<Download className="h-4 w-4" />}
              >
                Export JSON ({detections.length})
              </Button>
              <Button
                type="button"
                variant="danger"
                onClick={() => {
                  clearDetections()
                  showToast({ title: 'Audit history cleared', variant: 'info' })
                }}
                leftIcon={<Trash2 className="h-4 w-4" />}
              >
                Clear History
              </Button>
            </div>
          </div>
        </div>
      </div>

      <div className="flex justify-end pt-2">
        <Button type="button" onClick={save} disabled={saving} leftIcon={<Save className="h-4 w-4" />}>
          {saving ? 'Saving...' : 'Save Preferences'}
        </Button>
      </div>
    </div>
  )
}
