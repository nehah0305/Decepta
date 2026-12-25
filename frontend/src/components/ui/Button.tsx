// What: This file implements the Button module in frontend/src/components/ui/Button.tsx.
// How: Provides restrained, high-contrast button variants with crisp hover/focus states.
// Input: ButtonHTMLAttributes, variant, fullWidth, and optional leftIcon.
// Output: Styled HTML button element.

import type { ButtonHTMLAttributes, ReactNode } from 'react'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant
  fullWidth?: boolean
  leftIcon?: ReactNode
}

const variants: Record<Variant, string> = {
  primary:
    'bg-teal-600 text-white hover:bg-teal-500 border border-teal-500/40 shadow-sm',
  secondary:
    'bg-brand-card2 text-brand-text border border-brand-border hover:bg-white/[0.07] hover:border-white/15',
  ghost:
    'bg-transparent text-brand-subtle hover:bg-white/[0.05] hover:text-brand-text',
  danger:
    'bg-rose-500/15 text-rose-300 border border-rose-500/25 hover:bg-rose-500/25',
}

export const Button = ({
  children,
  variant = 'primary',
  fullWidth,
  leftIcon,
  className = '',
  ...props
}: ButtonProps) => (
  <button
    className={`inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-bright/60 disabled:cursor-not-allowed disabled:opacity-50 ${variants[variant]} ${fullWidth ? 'w-full' : ''} ${className}`}
    {...props}
  >
    {leftIcon}
    {children}
  </button>
)
