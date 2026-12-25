// What: This file implements the Analysis module in frontend/src/pages/Analysis.tsx.
// How: Resolves the requested detection record (or latest) and renders AnalysisCard cleanly.
// Input: Route parameter `id`.
// Output: Detailed forensic audit page.

import { useMemo } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, Download, History, ShieldCheck } from 'lucide-react'
import { AnalysisCard } from '../components/analysis/AnalysisCard'
import { Button } from '../components/ui/Button'
import { useDetection } from '../hooks/useDetection'
import { downloadForensicReport } from '../utils/reportGenerator'

export const Analysis = () => {
  const { id = '' } = useParams()
  const { detections, getDetectionById } = useDetection()

  const analysis = useMemo(() => {
    if (id === 'latest' && detections.length > 0) {
      return detections[0]
    }
    return getDetectionById(id)
  }, [getDetectionById, id, detections])

  return (
    <div className="space-y-6 animate-fade-in">
      <header className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-brand-border pb-5">
        <div className="space-y-1.5">
          <div className="flex items-center gap-3">
            <Link to="/history">
              <Button variant="ghost" leftIcon={<ArrowLeft className="h-4 w-4" />} className="text-xs py-1 px-2.5">
                Back to History
              </Button>
            </Link>
            <span className="text-[11px] font-semibold uppercase tracking-wider text-brand-primary">
              Forensic Audit Document
            </span>
          </div>

          <h1 className="text-2xl sm:text-3xl font-display font-bold text-brand-text">
            Detailed Forensic Report
          </h1>
          <p className="text-sm text-brand-subtle">
            File-specific measurements, localized evidence, and model ablation context.
          </p>
        </div>

        {analysis ? (
          <Button
            onClick={() => downloadForensicReport(analysis)}
            leftIcon={<Download className="h-4 w-4" />}
            className="shrink-0 self-start md:self-auto"
          >
            Export Report
          </Button>
        ) : null}
      </header>

      {detections.length === 0 ? (
        <div className="rounded-2xl border border-brand-border bg-brand-card p-10 text-center space-y-4 shadow-xs">
          <div className="p-3 rounded-xl bg-brand-primary-soft text-brand-primary w-fit mx-auto border border-brand-border-glow">
            <ShieldCheck className="h-7 w-7" />
          </div>
          <div className="space-y-1 max-w-md mx-auto">
            <h3 className="text-lg font-display font-semibold text-brand-text">No Forensic Records Available</h3>
            <p className="text-brand-subtle text-sm">
              Run a deepfake detection scan first to generate a detailed report.
            </p>
          </div>
          <Link to="/detect" className="inline-block">
            <Button>Launch Deepfake Analyzer</Button>
          </Link>
        </div>
      ) : null}

      {detections.length > 0 && !analysis ? (
        <div className="rounded-2xl border border-brand-border bg-brand-card p-10 text-center space-y-4 shadow-xs">
          <div className="p-3 rounded-xl bg-brand-amber-soft text-brand-amber-deep w-fit mx-auto border border-brand-amber-border">
            <History className="h-7 w-7" />
          </div>
          <div className="space-y-1 max-w-md mx-auto">
            <h3 className="text-lg font-display font-semibold text-brand-text">Analysis Record Not Found</h3>
            <p className="text-brand-subtle text-sm">
              The requested report ID could not be located in current session history.
            </p>
          </div>
          <Link to={`/analysis/${detections[0].id}`} className="inline-block">
            <Button variant="secondary">View Latest Available Audit Report</Button>
          </Link>
        </div>
      ) : null}

      {analysis ? <AnalysisCard analysis={analysis} /> : null}
    </div>
  )
}
