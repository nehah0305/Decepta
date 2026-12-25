// What: This file implements the ConfidenceScore module in frontend/src/components/analysis/ConfidenceScore.tsx.
// How: Renders a crisp circular confidence gauge on light clinical surfaces.
// Input: confidence percentage (0-100) and optional isFake flag.
// Output: SVG radial progress indicator.

interface ConfidenceScoreProps {
  confidence: number
  isFake?: boolean
}

export const ConfidenceScore = ({ confidence, isFake }: ConfidenceScoreProps) => {
  const strokeColor = isFake ? '#d94848' : '#215e61'
  const circumference = 301.59
  const safeVal = Number.isFinite(Number(confidence)) ? Number(confidence) : 0
  const clamped = Math.max(0, Math.min(100, safeVal))

  return (
    <div className="relative h-32 w-32 flex items-center justify-center">
      <svg viewBox="0 0 120 120" className="h-full w-full -rotate-90">
        <circle cx="60" cy="60" r="48" stroke="#dedad9" strokeWidth="7" fill="none" />
        <circle
          cx="60"
          cy="60"
          r="48"
          stroke={strokeColor}
          strokeWidth="7.5"
          fill="none"
          strokeDasharray={circumference}
          strokeDashoffset={circumference - (circumference * clamped) / 100}
          strokeLinecap="round"
          className="transition-all duration-700 ease-out"
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center p-2">
        <p className="text-2xl font-bold font-display text-brand-text">{clamped.toFixed(1)}%</p>
        <p className="text-[10px] uppercase font-semibold tracking-wider text-brand-muted mt-0.5">
          Confidence
        </p>
      </div>
    </div>
  )
}
