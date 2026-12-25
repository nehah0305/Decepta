// What: This file implements the ForensicReasonsCard module in frontend/src/components/analysis/ForensicReasonsCard.tsx.
// How: Renders verdict banner, KernelSHAP attributions (when present), and localized forensic findings cleanly.
// Input: Verdict, resultLabel, confidence, fileType, reasons, and acousticShap.
// Output: Structured forensic verdict and evidence breakdown.

import { Activity, CheckCircle2, Crosshair, Layers, ShieldAlert, Volume2 } from 'lucide-react'
import type { AcousticShapItem, DetectionType, ForensicReason } from '../../types'

interface ForensicReasonsCardProps {
  verdict?: 'DEEPFAKE' | 'GENUINE'
  resultLabel: string
  confidence: number
  fileType?: DetectionType
  reasons?: ForensicReason[]
  acousticShap?: AcousticShapItem[]
}

export const ForensicReasonsCard = ({
  verdict = 'DEEPFAKE',
  resultLabel,
  confidence,
  fileType = 'video',
  reasons = [],
  acousticShap = [],
}: ForensicReasonsCardProps) => {
  const isFake = verdict === 'DEEPFAKE' || resultLabel.includes('FAKE')
  const isAudio = fileType === 'audio'

  return (
    <div className="rounded-2xl border border-brand-border bg-brand-card p-6 sm:p-7 space-y-6 shadow-sm">
      {/* Verdict Banner */}
      <div
        className={`rounded-xl p-5 border flex flex-col md:flex-row items-start md:items-center justify-between gap-5 ${
          isFake
            ? 'bg-rose-500/[0.07] border-rose-500/25 text-rose-100'
            : 'bg-emerald-500/[0.07] border-emerald-500/25 text-emerald-100'
        }`}
      >
        <div className="flex items-start sm:items-center gap-4 min-w-0">
          <div
            className={`p-3 rounded-xl shrink-0 border ${
              isFake
                ? 'bg-rose-500/15 text-rose-400 border-rose-500/30'
                : 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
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
                  ? `Model confidence is ${confidence.toFixed(1)}% that this audio track was generated or cloned using synthetic vocoders.`
                  : `Model confidence is ${confidence.toFixed(1)}% that this media contains artificial facial or temporal manipulations.`
                : isAudio
                ? `Model confidence is ${confidence.toFixed(1)}% that this audio exhibits natural vocal tract acoustics and organic speech dynamics.`
                : `Model confidence is ${confidence.toFixed(1)}% that this media reflects natural facial geometry and authentic capture physics.`}
            </p>
          </div>
        </div>

        <div className="shrink-0 w-full sm:w-auto px-5 py-3 rounded-xl bg-brand-surface/80 border border-white/10 text-left sm:text-right">
          <p className="text-[10px] uppercase font-semibold tracking-wider text-brand-muted">
            {isAudio ? 'Acoustic Confidence' : 'Overall Confidence'}
          </p>
          <p className="text-2xl font-display font-bold text-brand-text">{confidence.toFixed(1)}%</p>
        </div>
      </div>

      {/* Acoustic SHAP Attributions Bar (Audio or Multimodal Video with speech) */}
      {acousticShap.length > 0 && (
        <div className="rounded-xl border border-brand-border bg-brand-surface/70 p-5 space-y-4">
          <div className="flex items-center justify-between gap-2 flex-wrap border-b border-brand-border pb-3">
            <div className="flex items-center gap-2 text-brand-text">
              <Activity className="h-4 w-4 text-brand-bright" />
              <h4 className="font-semibold text-sm tracking-tight">
                KernelSHAP Acoustic Feature Attribution (68-Descriptor Audit)
              </h4>
            </div>
            <span className="text-[11px] font-mono text-brand-muted">
              (+) synthetic indicator • (−) organic indicator
            </span>
          </div>

          <div className="grid gap-2.5 sm:grid-cols-2">
            {acousticShap.map((item, i) => {
              const isPositive = item.value >= 0
              const absVal = Math.min(Math.abs(item.value) / 4.0, 1.0)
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
                          isPositive ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {isPositive ? `+${item.value.toFixed(3)}` : item.value.toFixed(3)}
                      </span>
                    </div>
                    <div className="h-1.5 w-full bg-brand-bg rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${isPositive ? 'bg-rose-400' : 'bg-emerald-400'}`}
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
              <Volume2 className="h-4 w-4 text-brand-bright" />
            ) : (
              <Layers className="h-4 w-4 text-brand-bright" />
            )}
            <h3 className="text-base font-semibold tracking-tight">
              {isAudio ? 'Acoustic Forensic Anomaly Localization' : 'Forensic Breakdown & Localization'}
            </h3>
          </div>
          <span className="text-xs text-brand-muted font-mono">
            {isAudio ? 'Acoustic Transformer (LAV-DF)' : 'ResNet-50 Stage B + 2D FFT + Acoustic Engine'}
          </span>
        </div>

        {reasons.length > 0 ? (
          <div className="grid gap-4 grid-cols-1 md:grid-cols-3">
            {reasons.map((item, idx) => (
              <div
                key={idx}
                className="rounded-xl border border-brand-border bg-brand-surface/80 p-4 space-y-3 flex flex-col justify-between"
              >
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-brand-muted">
                      Finding #{idx + 1}
                    </span>
                    <span
                      className={`text-[10px] uppercase font-semibold px-2 py-0.5 rounded-full border ${
                        item.severity === 'High'
                          ? 'bg-rose-500/10 text-rose-300 border-rose-500/25'
                          : item.severity === 'Medium'
                          ? 'bg-amber-500/10 text-amber-300 border-amber-500/25'
                          : 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25'
                      }`}
                    >
                      {item.severity}
                    </span>
                  </div>

                  <h4 className="text-sm font-semibold text-brand-text leading-snug">{item.category}</h4>

                  <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-brand-card text-brand-subtle text-xs border border-brand-border">
                    <Crosshair className="h-3.5 w-3.5 shrink-0 text-brand-bright" />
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
          <div className="rounded-xl border border-brand-border bg-brand-surface/60 p-6 text-sm text-brand-subtle text-center space-y-1">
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
