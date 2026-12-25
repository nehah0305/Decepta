// What: This file implements the Badge module in frontend/src/components/ui/Badge.tsx.
// How: Renders calm, accessible semantic status pills.
// Input: label string and semantic tone.
// Output: Styled inline badge span.

interface BadgeProps {
  label: string
  tone?: 'success' | 'warning' | 'error' | 'neutral'
}

const tones = {
  success: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25',
  warning: 'bg-amber-500/10 text-amber-300 border-amber-500/25',
  error: 'bg-rose-500/10 text-rose-300 border-rose-500/25',
  neutral: 'bg-white/[0.04] text-brand-subtle border-brand-border',
}

export const Badge = ({ label, tone = 'neutral' }: BadgeProps) => (
  <span
    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${tones[tone]}`}
  >
    {label}
  </span>
)
