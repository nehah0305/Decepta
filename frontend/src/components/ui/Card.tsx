// What: This file implements the Card module in frontend/src/components/ui/Card.tsx.
// How: Provides a clean white surface card with crisp slate borders.
// Input: Child React nodes and optional className.
// Output: Styled section container.

import type { ReactNode } from 'react'

interface CardProps {
  children: ReactNode
  className?: string
}

export const Card = ({ children, className = '' }: CardProps) => (
  <section
    className={`rounded-2xl border border-brand-border bg-brand-card p-6 shadow-xs ${className}`}
  >
    {children}
  </section>
)
