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
      <label htmlFor={inputId} className="text-sm font-medium text-slate-700 block">
        {label}
      </label>
      <input
        id={inputId}
        className={`w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500/30 focus-visible:border-indigo-500 ${
          error ? 'border-rose-400' : ''
        } ${className}`}
        {...props}
      />
      {error ? <p className="text-xs text-rose-600">{error}</p> : null}
    </div>
  )
}
