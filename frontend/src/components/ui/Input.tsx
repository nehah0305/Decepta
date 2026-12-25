// What: This file implements the Input module in frontend/src/components/ui/Input.tsx.
// How: Provides crisp form input styling with accessible labels and error states.
// Input: InputHTMLAttributes, label, and optional error message.
// Output: Labeled input field.

import type { InputHTMLAttributes } from 'react'

interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  label: string
  error?: string
}

export const Input = ({ label, id, error, className = '', ...props }: InputProps) => {
  const inputId = id ?? label.toLowerCase().replace(/\s+/g, '-')

  return (
    <div className="space-y-1.5">
      <label htmlFor={inputId} className="text-sm font-medium text-brand-subtle block">
        {label}
      </label>
      <input
        id={inputId}
        className={`w-full rounded-xl border border-brand-border bg-brand-card px-3.5 py-2.5 text-sm text-brand-text placeholder:text-brand-muted transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-primary/30 focus-visible:border-brand-primary ${
          error ? 'border-rose-400' : ''
        } ${className}`}
        {...props}
      />
      {error ? <p className="text-xs text-rose-600">{error}</p> : null}
    </div>
  )
}
