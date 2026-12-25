// What: This file implements the Badge module in frontend/src/components/ui/Badge.tsx.
// How: Renders high-contrast semantic status pills on light surfaces.
// Input: label string and semantic tone.
// Output: Styled inline badge span.

interface BadgeProps {
  label: string
  tone?: 'success' | 'warning' | 'error' | 'neutral'
}

const tones = {
  success: 'bg-brand-primary-soft text-brand-primary border-brand-border-glow',
  warning: 'bg-brand-amber-soft text-brand-amber-deep border-brand-amber-border',
  error: 'bg-rose-50 text-rose-700 border-rose-200',
  neutral: 'bg-brand-card2 text-brand-subtle border-brand-border',
}

export const Badge = ({ label, tone = 'neutral' }: BadgeProps) => (
  <span
    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${tones[tone]}`}
  >
    {label}
  </span>
)
