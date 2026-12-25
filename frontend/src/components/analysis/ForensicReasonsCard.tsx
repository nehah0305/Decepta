// What: This file implements the ForensicReasonsCard module in frontend/src/components/analysis/ForensicReasonsCard.tsx.
// How: Safely renders verdict banner, KernelSHAP attributions, and localized forensic findings with null guards.
// Input: Verdict, resultLabel, confidence, fileType, reasons, and acousticShap.
// Output: Structured forensic verdict and evidence breakdown.

import { Activity, CheckCircle2, Crosshair, Layers, ShieldAlert, Volume2 } from 'lucide-react'
import type { AcousticShapItem, DetectionType, ForensicReason } from '../../types'

interface ForensicReasonsCardProps {
  verdict?: 'DEEPFAKE' | 'GENUINE'
  resultLabel?: string
  confidence?: number
  fileType?: DetectionType
  reasons?: ForensicReason[] | null
  acousticShap?: AcousticShapItem[] | null
}

export const ForensicReasonsCard = ({
  verdict = 'DEEPFAKE',
  resultLabel = '',
  confidence = 0,
  fileType = 'video',
  reasons,
  acousticShap,
}: ForensicReasonsCardProps) => {
  const safeReasons = Array.isArray(reasons) ? reasons : []
  const safeShap = Array.isArray(acousticShap) ? acousticShap : []
  const safeConfidence = Number.isFinite(Number(confidence)) ? Number(confidence) : 0
  const isFake = verdict === 'DEEPFAKE' || resultLabel.includes('FAKE')
  const isAudio = fileType === 'audio'

  return (
    <div className="rounded-2xl border border-brand-border bg-brand-card p-6 sm:p-7 space-y-6 shadow-xs">
      {/* Verdict Banner */}
      <div
        className={`rounded-xl p-5 border flex flex-col md:flex-row items-start md:items-center justify-between gap-5 ${
          isFake
            ? 'bg-rose-50 border-rose-200 text-rose-950'
            : 'bg-brand-primary-soft border-brand-border-glow text-brand-charcoal'
        }`}
      >
        <div className="flex items-start sm:items-center gap-4 min-w-0">
          <div
            className={`p-3 rounded-xl shrink-0 border ${
              isFake
                ? 'bg-brand-card text-rose-600 border-rose-200'
                : 'bg-brand-card text-brand-primary border-brand-border-glow'
            }`}
          >
            {isFake ? <ShieldAlert className="h-6 w-6" /> : <CheckCircle2 className="h-6 w-6" />}
          </div>
          <div className="space-y-1 min-w-0">
            <span className="text-[11px] uppercase tracking-wider font-semibold opacity-75 block">
              {isAudio ? 'Acoustic Stream Verdict' : 'Multimodal Video Verdict'}
            </span>
            <h2 className="text-xl sm:text-2xl font-display font-bold tracking-tight">
              {isFake
                ? isAudio
                  ? 'Synthetic Voice Detected'
                  : 'Deepfake Manipulation Detected'
                : isAudio
                ? 'Genuine Human Speech Verified'
                : 'Media Verified Authentic'}
            </h2>
            <p className="text-xs sm:text-sm opacity-85 leading-relaxed max-w-2xl">
              {isFake
                ? isAudio
                  ? `Model confidence is ${safeConfidence.toFixed(1)}% that this audio track was generated or cloned using synthetic vocoders.`
                  : `Model confidence is ${safeConfidence.toFixed(1)}% that this media contains artificial facial or temporal manipulations.`
                : isAudio
                ? `Model confidence is ${safeConfidence.toFixed(1)}% that this audio exhibits natural vocal tract acoustics and organic speech dynamics.`
                : `Model confidence is ${safeConfidence.toFixed(1)}% that this media reflects natural facial geometry and authentic capture physics.`}
            </p>
          </div>
        </div>

        <div className="shrink-0 w-full sm:w-auto px-5 py-3 rounded-xl bg-brand-card border border-brand-border text-left sm:text-right shadow-xs">
          <p className="text-[10px] uppercase font-semibold tracking-wider text-brand-muted">
            {isAudio ? 'Acoustic Confidence' : 'Overall Confidence'}
          </p>
          <p className="text-2xl font-display font-bold text-brand-text">{safeConfidence.toFixed(1)}%</p>
        </div>
      </div>

      {/* Acoustic SHAP Attributions */}
      {safeShap.length > 0 && (
        <div className="rounded-xl border border-brand-border bg-brand-bg/75 p-5 space-y-4">
          <div className="flex items-center justify-between gap-2 flex-wrap border-b border-brand-border pb-3">
            <div className="flex items-center gap-2 text-brand-text">
              <Activity className="h-4 w-4 text-brand-amber-deep" />
              <h4 className="font-semibold text-sm tracking-tight">
                KernelSHAP Acoustic Feature Attribution (68-Descriptor Audit)
              </h4>
            </div>
            <span className="text-[11px] font-mono text-brand-muted">
              (+) synthetic indicator • (−) organic indicator
            </span>
          </div>

          <div className="grid gap-2.5 sm:grid-cols-2">
            {safeShap.map((item, i) => {
              const val = Number(item.value) || 0
              const isPositive = val >= 0
              const absVal = Math.min(Math.abs(val) / 4.0, 1.0)
              const widthPct = Math.max(absVal * 100, 8)

              return (
                <div
                  key={`${item.feature}-${i}`}
                  className="flex items-center justify-between gap-3 p-3 rounded-xl bg-brand-card border border-brand-border text-xs"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between mb-1.5">
                      <span className="font-mono text-[11px] font-medium text-brand-text truncate">
                        {item.feature}
                      </span>
                      <span
                        className={`font-mono font-semibold text-[11px] ${
                          isPositive ? 'text-rose-600' : 'text-brand-primary'
                        }`}
                      >
                        {isPositive ? `+${val.toFixed(3)}` : val.toFixed(3)}
                      </span>
                    </div>
                    <div className="h-1.5 w-full bg-brand-card2 rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${isPositive ? 'bg-rose-500' : 'bg-brand-primary'}`}
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Forensic Reasons & Anomaly Grid */}
      <div className="space-y-4">
        <div className="flex items-center justify-between gap-2 flex-wrap border-b border-brand-border pb-3">
          <div className="flex items-center gap-2 text-brand-text">
            {isAudio ? (
              <Volume2 className="h-4 w-4 text-brand-primary" />
            ) : (
              <Layers className="h-4 w-4 text-brand-primary" />
            )}
            <h3 className="text-base font-semibold tracking-tight">
              {isAudio ? 'Acoustic Forensic Anomaly Localization' : 'Forensic Breakdown & Localization'}
            </h3>
          </div>
          <span className="text-xs text-brand-muted font-mono">
            {isAudio ? 'Acoustic Transformer (LAV-DF)' : 'ResNet-50 Stage B + 2D FFT + Acoustic Engine'}
          </span>
        </div>

        {safeReasons.length > 0 ? (
          <div className="grid gap-4 grid-cols-1 md:grid-cols-3">
            {safeReasons.map((item, idx) => (
              <div
                key={idx}
                className="rounded-xl border border-brand-border bg-brand-bg/65 p-4 space-y-3 flex flex-col justify-between"
              >
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-brand-muted">
                      Finding #{idx + 1}
                    </span>
                    <span
                      className={`text-[10px] uppercase font-semibold px-2 py-0.5 rounded-full border ${
                        item.severity === 'High'
                          ? 'bg-rose-50 text-rose-700 border-rose-200'
                          : item.severity === 'Medium'
                          ? 'bg-brand-amber-soft text-brand-amber-deep border-brand-amber-border'
                          : 'bg-brand-primary-soft text-brand-primary border-brand-border-glow'
                      }`}
                    >
                      {item.severity}
                    </span>
                  </div>

                  <h4 className="text-sm font-semibold text-brand-text leading-snug">{item.category}</h4>

                  <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-brand-card text-brand-subtle text-xs border border-brand-border">
                    <Crosshair className="h-3.5 w-3.5 shrink-0 text-brand-primary" />
                    <span className="font-mono text-[11px] truncate" title={item.location}>
                      {item.location}
                    </span>
                  </div>

                  <p className="text-xs text-brand-subtle leading-relaxed">{item.description}</p>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded-xl border border-brand-border bg-brand-bg p-6 text-sm text-brand-subtle text-center space-y-1">
            <p className="font-medium text-brand-text">No Anomaly Artifacts Identified</p>
            <p className="text-xs text-brand-muted">
              {isAudio
                ? 'Acoustic formant harmonics and 68 descriptors indicate organic vocal tract physiology.'
                : 'Spatial and spectral measurements indicate natural facial coherence.'}
            </p>
          </div>
        )}
      </div>
    </div>
  )
}
