// What: This file implements the Toast module in frontend/src/components/ui/Toast.tsx.
// How: Renders toast notifications with tone-appropriate icons and clean dismissal.
// Input: None (reads from useToast).
// Output: Fixed viewport toast container.

import { CheckCircle2, AlertCircle, Info, X } from 'lucide-react'
import { useToast } from '../../hooks/useToast'

const iconMap = {
  success: { Icon: CheckCircle2, color: 'text-emerald-400' },
  error: { Icon: AlertCircle, color: 'text-rose-400' },
  info: { Icon: Info, color: 'text-brand-bright' },
}

export const ToastViewport = () => {
  const { toasts, dismissToast } = useToast()

  return (
    <div className="pointer-events-none fixed right-4 top-4 z-50 flex w-full max-w-sm flex-col gap-2">
      {toasts.map((toast) => {
        const variant = toast.variant ?? 'info'
        const { Icon, color } = iconMap[variant]
        return (
          <div
            key={toast.id}
            className="pointer-events-auto animate-slide-in rounded-xl border border-brand-border bg-brand-card p-3.5 text-sm shadow-xl"
          >
            <div className="flex items-start gap-2.5">
              <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${color}`} />
              <div className="flex-1 min-w-0">
                <p className="font-medium text-brand-text">{toast.title}</p>
                {toast.description ? (
                  <p className="mt-0.5 text-xs text-brand-subtle leading-relaxed">{toast.description}</p>
                ) : null}
              </div>
              <button
                type="button"
                aria-label="Dismiss notification"
                onClick={() => dismissToast(toast.id)}
                className="rounded-md p-1 text-brand-muted transition hover:bg-brand-card2 hover:text-brand-text"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>
        )
      })}
    </div>
  )
}
