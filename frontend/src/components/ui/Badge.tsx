// What: This file implements the Badge module in frontend/src/components/ui/Badge.tsx.
// How: Renders high-contrast semantic status pills on light surfaces.
// Input: label string and semantic tone.
// Output: Styled inline badge span.

interface BadgeProps {
  label: string
  tone?: 'success' | 'warning' | 'error' | 'neutral'
}

const tones = {
  success: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  warning: 'bg-amber-50 text-amber-700 border-amber-200',
  error: 'bg-rose-50 text-rose-700 border-rose-200',
  neutral: 'bg-slate-100 text-slate-700 border-slate-200',
}

export const Badge = ({ label, tone = 'neutral' }: BadgeProps) => (
  <span
    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${tones[tone]}`}
  >
    {label}
  </span>
)
