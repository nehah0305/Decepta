// What: This file implements the MetricsCard module in frontend/src/components/analysis/MetricsCard.tsx.
// How: Displays a clean single-metric tile on crisp light surfaces.
// Input: label, value, and optional icon.
// Output: Styled metric tile.

import type { ReactNode } from 'react'

interface MetricsCardProps {
  label: string
  value: string
  icon?: ReactNode
}

export const MetricsCard = ({ label, value, icon }: MetricsCardProps) => (
  <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 space-y-1.5">
    <div className="flex items-center justify-between gap-2">
      <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">{label}</p>
      {icon ? <span className="text-slate-500">{icon}</span> : null}
    </div>
    <p className="text-base font-semibold text-slate-900 truncate" title={value}>
      {value}
    </p>
  </div>
)
