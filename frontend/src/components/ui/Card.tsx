// What: This file implements the Card module in frontend/src/components/ui/Card.tsx.
// How: Provides a clean dark slate container with a hairline border.
// Input: Child React nodes and optional className.
// Output: Styled section container.

import type { ReactNode } from 'react'

interface CardProps {
  children: ReactNode
  className?: string
}

export const Card = ({ children, className = '' }: CardProps) => (
  <section
    className={`rounded-2xl border border-brand-border bg-brand-card p-6 shadow-sm ${className}`}
  >
    {children}
  </section>
)
