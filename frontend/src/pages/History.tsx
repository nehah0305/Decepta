// What: This file implements the History module in frontend/src/pages/History.tsx.
// How: Provides search by filename or ID, modality and verdict filtering, report export, and record management.
// Input: Detections list from useDetection.
// Output: Searchable audit log view.

import { Download, ExternalLink, Search, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { formatDate } from '../data/mockData'
import { useDetection } from '../hooks/useDetection'
import { useToast } from '../hooks/useToast'
import { downloadForensicReport } from '../utils/reportGenerator'

export const History = () => {
  const { detections, deleteDetection, clearDetections } = useDetection()
  const { showToast } = useToast()

  const [query, setQuery] = useState('')
  const [typeFilter, setTypeFilter] = useState<'all' | 'video' | 'audio'>('all')
  const [verdictFilter, setVerdictFilter] = useState<'all' | 'DEEPFAKE' | 'GENUINE'>('all')

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return detections.filter((item) => {
      const matchedQuery =
        !q ||
        (item.fileName || '').toLowerCase().includes(q) ||
        (item.id || '').toLowerCase().includes(q)
      const matchedType = typeFilter === 'all' ? true : item.fileType === typeFilter
      const matchedVerdict = verdictFilter === 'all' ? true : item.verdict === verdictFilter
      return matchedQuery && matchedType && matchedVerdict
    })
  }, [detections, query, typeFilter, verdictFilter])

  return (
    <div className="space-y-6 animate-fade-in">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="space-y-1">
          <p className="text-xs font-semibold uppercase tracking-wider text-brand-primary">
            Audit Logs &amp; Archive
          </p>
          <h1 className="text-2xl sm:text-3xl font-display font-bold text-brand-text">
            Forensic History
          </h1>
          <p className="text-sm text-brand-subtle">
            Search, inspect, and export forensic audit reports for past scans.
          </p>
        </div>

        {detections.length > 0 ? (
          <Button
            variant="ghost"
            onClick={() => {
              clearDetections()
              showToast({ title: 'Audit history cleared', variant: 'info' })
            }}
            leftIcon={<Trash2 className="h-4 w-4" />}
            className="text-xs text-brand-muted hover:text-rose-600 self-start sm:self-auto"
          >
            Clear All
          </Button>
        ) : null}
      </header>

      <div className="rounded-2xl border border-brand-border bg-brand-card p-5 space-y-3 shadow-xs">
        <div className="grid gap-3 md:grid-cols-[1fr_160px_160px]">
          <label className="relative">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-brand-muted" />
            <input
              className="w-full rounded-xl border border-brand-border bg-brand-bg py-2.5 pl-10 pr-4 text-sm text-brand-text placeholder:text-brand-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-primary/30 focus-visible:bg-brand-card"
              placeholder="Search by filename or ID..."
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>

          <select
            className="rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-primary/30"
            value={typeFilter}
            onChange={(event) => setTypeFilter(event.target.value as 'all' | 'video' | 'audio')}
            aria-label="Filter history by media type"
          >
            <option value="all">All Media</option>
            <option value="video">Video Only</option>
            <option value="audio">Audio Only</option>
          </select>

          <select
            className="rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-primary/30"
            value={verdictFilter}
            onChange={(event) => setVerdictFilter(event.target.value as 'all' | 'DEEPFAKE' | 'GENUINE')}
            aria-label="Filter history by verdict"
          >
            <option value="all">All Verdicts</option>
            <option value="DEEPFAKE">Deepfake</option>
            <option value="GENUINE">Genuine</option>
          </select>
        </div>
        <div className="flex items-center justify-between text-xs text-brand-muted">
          <span>
            Showing {filtered.length} of {detections.length} record{detections.length !== 1 ? 's' : ''}
          </span>
          <span className="font-mono">Local Session Archive</span>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-2xl border border-brand-border bg-brand-card p-12 text-center space-y-2 shadow-xs">
          <p className="text-brand-text text-base font-medium">
            {detections.length === 0 ? 'No detection history available' : 'No matching audit records'}
          </p>
          <p className="text-brand-muted text-sm">
            {detections.length === 0
              ? 'Run a deepfake detection scan to populate history.'
              : 'Try adjusting your search query or filters.'}
          </p>
        </div>
      ) : (
        <div className="space-y-2.5">
          {filtered.map((item) => {
            const isFake = item.verdict === 'DEEPFAKE' || (item.result || '').includes('FAKE')
            const safeConfidence = Number.isFinite(Number(item.confidence)) ? Number(item.confidence) : 0

            return (
              <article
                key={item.id}
                className="rounded-xl border border-brand-border bg-brand-card p-4 sm:p-5 transition-colors hover:border-brand-border-glow shadow-xs"
              >
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-[2fr_1fr_0.9fr_1fr_auto] lg:items-center">
                  <div className="min-w-0">
                    <p className="font-medium text-brand-text truncate text-sm">{item.fileName}</p>
                    <p className="text-[11px] text-brand-muted mt-0.5 uppercase tracking-wider font-mono">
                      {(item.fileType || 'video').toUpperCase()} • {item.id.slice(0, 12)}
                    </p>
                  </div>

                  <div>
                    <Badge label={isFake ? 'DEEPFAKE' : 'GENUINE'} tone={isFake ? 'error' : 'success'} />
                  </div>

                  <div>
                    <p className="text-[10px] text-brand-muted uppercase tracking-wider font-semibold">
                      Confidence
                    </p>
                    <p className="text-sm font-mono font-semibold text-brand-text">
                      {safeConfidence.toFixed(1)}%
                    </p>
                  </div>

                  <div>
                    <p className="text-[10px] text-brand-muted uppercase tracking-wider font-semibold">
                      Date
                    </p>
                    <p className="text-xs text-brand-subtle">{formatDate(item.createdAt)}</p>
                  </div>

                  <div className="flex items-center gap-2">
                    <Button
                      variant="secondary"
                      onClick={() => downloadForensicReport(item)}
                      leftIcon={<Download className="h-3.5 w-3.5" />}
                      className="text-xs py-1.5 px-3"
                    >
                      Report
                    </Button>
                    <Link to={`/analysis/${item.id}`}>
                      <Button
                        variant="secondary"
                        leftIcon={<ExternalLink className="h-3.5 w-3.5" />}
                        className="text-xs py-1.5 px-3"
                      >
                        Inspect
                      </Button>
                    </Link>
                    <button
                      type="button"
                      aria-label={`Delete ${item.fileName}`}
                      onClick={() => {
                        deleteDetection(item.id)
                        showToast({ title: 'Record removed', variant: 'info' })
                      }}
                      className="p-1.5 rounded-lg text-brand-muted hover:text-rose-600 hover:bg-rose-50 transition-colors"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              </article>
            )
          })}
        </div>
      )}
    </div>
  )
}
