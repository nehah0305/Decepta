// What: This file implements the Button module in frontend/src/components/ui/Button.tsx.
// How: Provides crisp, accessible button variants for light clinical surfaces.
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
    'bg-indigo-600 text-white hover:bg-indigo-700 border border-indigo-600 shadow-xs',
  secondary:
    'bg-white text-slate-800 border border-slate-200 hover:bg-slate-50 hover:border-slate-300 shadow-xs',
  ghost:
    'bg-transparent text-slate-600 hover:bg-slate-100 hover:text-slate-900',
  danger:
    'bg-rose-50 text-rose-700 border border-rose-200 hover:bg-rose-100',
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
    className={`inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500/40 disabled:cursor-not-allowed disabled:opacity-50 ${variants[variant]} ${fullWidth ? 'w-full' : ''} ${className}`}
    {...props}
  >
    {leftIcon}
    {children}
  </button>
)
