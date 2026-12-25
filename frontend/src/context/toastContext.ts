// What: This file defines the ToastContext contract in frontend/src/context/toastContext.ts.
// How: It separates context creation from the provider component.
// Input: ToastItem shape.
// Output: Exported ToastContext and ToastContextValue.

import { createContext } from 'react'

export interface ToastItem {
  id: string
  title: string
  description?: string
  variant?: 'success' | 'error' | 'info'
}

export interface ToastContextValue {
  toasts: ToastItem[]
  showToast: (toast: Omit<ToastItem, 'id'>) => void
  dismissToast: (id: string) => void
}

export const ToastContext = createContext<ToastContextValue | null>(null)
