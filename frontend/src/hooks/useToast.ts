// What: This file defines the useToast hook in frontend/src/hooks/useToast.ts.
// How: It consumes ToastContext and validates provider membership.
// Input: None.
// Output: Toast state and notification trigger helpers.

import { useContext } from 'react'
import { ToastContext } from '../context/toastContext'

export const useToast = () => {
  const context = useContext(ToastContext)
  if (!context) {
    throw new Error('useToast must be used within ToastProvider')
  }

  return context
}
