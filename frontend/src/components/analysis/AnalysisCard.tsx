// What: This file implements the AnalysisCard module in frontend/src/components/analysis/AnalysisCard.tsx.
// How: Safely displays detailed verdict summary, telemetry, timeline, waveform, and ablation matrix.
// Input: DetectionRecord analysis object.
// Output: Complete forensic audit breakdown view.

import { Activity, CheckCircle2, Clock, Cpu, Download, FileText, RefreshCw, Volume2 } from 'lucide-react'
import { Link } from 'react-router-dom'
import { formatDate } from '../../data/mockData'
import type { DetectionRecord } from '../../types'
import { downloadForensicReport } from '../../utils/reportGenerator'
import { Badge } from '../ui/Badge'
import { Button } from '../ui/Button'
import { Card } from '../ui/Card'
import { AblationTable } from './AblationTable'
import { ConfidenceScore } from './ConfidenceScore'
import { DetectionTimeline } from './DetectionTimeline'
import { ForensicReasonsCard } from './ForensicReasonsCard'
import { MetricsCard } from './MetricsCard'

interface AnalysisCardProps {
  analysis: DetectionRecord
}

export const AnalysisCard = ({ analysis }: AnalysisCardProps) => {
  const fileType = analysis.fileType === 'audio' ? 'audio' : 'video'
  const isAudio = fileType === 'audio'
  const safeResult = analysis.result || ''
  const isFake = analysis.verdict === 'DEEPFAKE' || safeResult.includes('FAKE')
  const safeConfidence = Number.isFinite(Number(analysis.confidence)) ? Number(analysis.confidence) : 0
  const safeProcessingTime = Number.isFinite(Number(analysis.processingTime))
    ? Number(analysis.processingTime)
    : 0
  const raw = analysis.raw
  const waveformPeaks = Array.isArray(analysis.waveform?.peaks) ? analysis.waveform.peaks : []
  const waveformDuration =
    typeof analysis.waveform?.durationSeconds === 'number' ? analysis.waveform.durationSeconds : 0

  const timeline = isAudio
    ? [
        { label: 'Audio Framing (16 kHz)', start: 0, end: 25, active: true },
        { label: '68 Acoustic Descriptors', start: 25, end: 55, active: true },
        { label: 'Acoustic Transformer', start: 55, end: 80, active: true },
        { label: 'KernelSHAP Audit', start: 80, end: 100, active: true },
      ]
    : [
        { label: 'Frame Sampling', start: 0, end: 20, active: true },
        { label: 'MTCNN Face Align', start: 20, end: 55, active: true },
        { label: 'ResNet-50 Dual Pass', start: 55, end: 85, active: true },
        { label: 'Multimodal Decision', start: 85, end: 100, active: true },
      ]

  const telemetryItems: Array<{ label: string; value: string }> = []
  if (raw) {
    if (typeof raw.pFakeVisual === 'number') {
      telemetryItems.push({ label: 'Visual P(Fake)', value: `${(raw.pFakeVisual * 100).toFixed(1)}%` })
    }
    if (typeof raw.pFakeAudio === 'number') {
      telemetryItems.push({ label: 'Embedded Audio P(Fake)', value: `${(raw.pFakeAudio * 100).toFixed(1)}%` })
    }
    if (typeof raw.pFake === 'number') {
      telemetryItems.push({ label: 'Acoustic P(Fake)', value: `${(raw.pFake * 100).toFixed(1)}%` })
    }
    if (typeof raw.fakeFrameFraction === 'number') {
      telemetryItems.push({ label: 'Flagged Frame Share', value: `${(raw.fakeFrameFraction * 100).toFixed(1)}%` })
    }
    if (typeof raw.avgConsecutiveMse === 'number') {
      telemetryItems.push({ label: 'Inter-Frame MSE', value: raw.avgConsecutiveMse.toFixed(1) })
    }
    if (raw.resolution) {
      telemetryItems.push({ label: 'Resolution', value: raw.resolution })
    }
    if (typeof raw.bitrateKbps === 'number' && raw.bitrateKbps > 0) {
      telemetryItems.push({ label: 'Est. Bitrate', value: `${raw.bitrateKbps.toFixed(0)} kbps` })
    }
    if (raw.decision) {
      telemetryItems.push({ label: 'Decision Signal', value: String(raw.decision).toUpperCase() })
    }
  }

  return (
    <div className="space-y-6">
      <ForensicReasonsCard
        verdict={analysis.verdict}
        resultLabel={safeResult}
        confidence={safeConfidence}
        fileType={fileType}
        reasons={analysis.reasons}
        acousticShap={analysis.acousticShap}
      />

      <Card className="space-y-6 p-6 sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-brand-border pb-5">
          <div className="min-w-0">
            <p className="text-[11px] uppercase tracking-wider text-brand-muted font-semibold">
              Audit Target Record
            </p>
            <h2 className="mt-1 text-xl font-display font-bold text-brand-text truncate">
              {analysis.fileName}
            </h2>
            <p className="mt-1 text-xs text-brand-muted font-mono">
              {fileType.toUpperCase()} • {analysis.id} • {formatDate(analysis.createdAt)}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <Badge
              label={
                isFake
                  ? isAudio
                    ? 'Synthetic Voice'
                    : 'Deepfake Detected'
                  : isAudio
                  ? 'Genuine Speech'
                  : 'Genuine Media'
              }
              tone={isFake ? 'error' : 'success'}
            />
            <Button
              variant="secondary"
              onClick={() => downloadForensicReport(analysis)}
              leftIcon={<Download className="h-4 w-4" />}
              className="text-xs py-2 px-3.5"
            >
              Export Report
            </Button>
            <Link to="/detect">
              <Button variant="ghost" leftIcon={<RefreshCw className="h-4 w-4" />} className="text-xs py-2 px-3">
                New Scan
              </Button>
            </Link>
          </div>
        </div>

        <div className="grid gap-6 grid-cols-1 lg:grid-cols-[210px_1fr] items-start">
          <div className="flex flex-col items-center justify-center rounded-xl border border-brand-border bg-brand-bg/75 p-5 space-y-2.5">
            <ConfidenceScore confidence={safeConfidence} isFake={isFake} />
            <div className="text-center space-y-0.5">
              <p className="text-xs font-semibold text-brand-text">
                {isFake ? 'Manipulation Signal' : 'Authentic Coherence'}
              </p>
              <p className="text-[11px] text-brand-muted">
                {isAudio ? 'Acoustic Transformer' : 'Multimodal Pipeline'}
              </p>
            </div>
          </div>

          <div className="space-y-4">
            <div className="grid gap-3 grid-cols-2 md:grid-cols-4">
              <MetricsCard
                label="Classification"
                value={isFake ? 'DEEPFAKE' : 'GENUINE'}
                icon={<FileText className="h-4 w-4" />}
              />
              <MetricsCard
                label="Confidence"
                value={`${safeConfidence.toFixed(1)}%`}
                icon={<CheckCircle2 className="h-4 w-4" />}
              />
              <MetricsCard
                label="Inference Time"
                value={`${safeProcessingTime}s`}
                icon={<Clock className="h-4 w-4" />}
              />
              <MetricsCard
                label="Model Engine"
                value={analysis.modelVersion || 'Multimodal Pipeline'}
                icon={isAudio ? <Volume2 className="h-4 w-4" /> : <Cpu className="h-4 w-4" />}
              />
            </div>

            <div className="rounded-xl border border-brand-border bg-brand-bg/75 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <p className="text-[11px] uppercase tracking-wider text-brand-muted font-semibold">
                  Pipeline Execution Timeline
                </p>
                <span className="text-[11px] text-brand-primary font-mono font-medium">100% Complete</span>
              </div>
              <DetectionTimeline events={timeline} />
            </div>
          </div>
        </div>

        {telemetryItems.length > 0 && (
          <div className="rounded-xl border border-brand-border bg-brand-bg/75 p-4 space-y-3">
            <p className="text-[11px] uppercase tracking-wider text-brand-muted font-semibold">
              File-Specific Signal Telemetry
            </p>
            <div className="grid gap-2.5 grid-cols-2 sm:grid-cols-4">
              {telemetryItems.map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-brand-border bg-brand-card px-3 py-2"
                >
                  <p className="text-[10px] uppercase tracking-wider text-brand-muted">{item.label}</p>
                  <p className="text-xs font-mono font-semibold text-brand-text mt-0.5">{item.value}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {waveformPeaks.length > 0 && (
          <div className="rounded-xl border border-brand-border bg-brand-bg/75 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-brand-text">
                <Activity className="h-4 w-4 text-brand-primary" />
                <span className="text-xs font-semibold uppercase tracking-wider">
                  Audio Energy Envelope
                </span>
              </div>
              <span className="text-xs font-mono text-brand-muted">
                {waveformDuration.toFixed(2)}s • 16 kHz Mono
              </span>
            </div>

            <div className="h-16 flex items-center justify-between gap-1 p-2 rounded-xl bg-brand-card border border-brand-border overflow-hidden">
              {waveformPeaks.slice(0, 56).map((peak, idx) => {
                const pVal = Number(peak) || 0
                const heightPct = Math.max(pVal * 100, 10)
                return (
                  <div
                    key={idx}
                    className={`flex-1 rounded-sm ${pVal > 0.72 ? 'bg-brand-amber' : 'bg-brand-primary/80'}`}
                    style={{ height: `${heightPct}%` }}
                    title={`Peak ${idx}: ${pVal.toFixed(3)}`}
                  />
                )
              })}
            </div>
          </div>
        )}
      </Card>

      <AblationTable />
    </div>
  )
}
