// What: This file implements the ToastProvider component in frontend/src/context/ToastProvider.tsx.
// How: It manages toast queue state and timed dismissal.
// Input: Child React nodes.
// Output: ToastContext.Provider wrapping the application tree.

import { useCallback, useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { generateUniqueId } from '../utils/id'
import { ToastContext } from './toastContext'
import type { ToastItem } from './toastContext'

export const ToastProvider = ({ children }: { children: ReactNode }) => {
  const [toasts, setToasts] = useState<ToastItem[]>([])

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((item) => item.id !== id))
  }, [])

  const showToast = useCallback(
    (toast: Omit<ToastItem, 'id'>) => {
      const id = generateUniqueId('toast')
      setToasts((prev) => [...prev, { ...toast, id }])
      window.setTimeout(() => dismissToast(id), 3600)
    },
    [dismissToast],
  )

  const value = useMemo(
    () => ({ toasts, showToast, dismissToast }),
    [dismissToast, showToast, toasts],
  )

  return <ToastContext.Provider value={value}>{children}</ToastContext.Provider>
}
