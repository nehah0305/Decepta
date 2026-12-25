// What: This file implements the MetricsCard module in frontend/src/components/analysis/MetricsCard.tsx.
// How: Displays a clean single-metric tile with restrained borders and crisp alignment.
// Input: label, value, and optional icon.
// Output: Styled metric tile.

import type { ReactNode } from 'react'

interface MetricsCardProps {
  label: string
  value: string
  icon?: ReactNode
}

export const MetricsCard = ({ label, value, icon }: MetricsCardProps) => (
  <div className="rounded-xl border border-brand-border bg-brand-surface/80 p-3.5 space-y-1.5">
    <div className="flex items-center justify-between gap-2">
      <p className="text-[11px] font-medium uppercase tracking-wider text-brand-muted">{label}</p>
      {icon ? <span className="text-brand-subtle">{icon}</span> : null}
    </div>
    <p className="text-base font-semibold text-brand-text truncate" title={value}>
      {value}
    </p>
  </div>
)
