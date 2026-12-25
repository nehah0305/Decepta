// What: This file implements the ErrorBoundary component in frontend/src/components/ui/ErrorBoundary.tsx.
// How: Catches unexpected React render errors and offers recovery actions instead of a blank page.
// Input: Child React nodes.
// Output: Protected subtree or diagnostic recovery card.

import { Component } from 'react'
import type { ErrorInfo, ReactNode } from 'react'
import { AlertTriangle, RotateCcw } from 'lucide-react'

interface ErrorBoundaryProps {
  children: ReactNode
}

interface ErrorBoundaryState {
  hasError: boolean
  errorMessage: string
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    errorMessage: '',
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || 'Unexpected rendering error occurred.',
    }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[Decepta UI ErrorBoundary]', error, info)
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-brand-bg text-brand-text flex items-center justify-center p-6">
          <div className="max-w-md w-full rounded-2xl border border-brand-border bg-brand-card p-7 space-y-4 shadow-sm">
            <div className="flex items-center gap-3 text-rose-600">
              <AlertTriangle className="h-6 w-6 shrink-0" />
              <h1 className="text-lg font-display font-bold text-brand-text">
                Display Recovery Required
              </h1>
            </div>
            <p className="text-sm text-brand-subtle leading-relaxed">
              An unexpected data format caused a display error: <code className="font-mono text-xs">{this.state.errorMessage}</code>
            </p>
            <div className="flex flex-wrap gap-2.5 pt-2">
              <button
                type="button"
                onClick={() => {
                  this.setState({ hasError: false, errorMessage: '' })
                  window.location.href = '/detect'
                }}
                className="inline-flex items-center gap-2 rounded-xl bg-brand-primary px-4 py-2 text-sm font-medium text-white hover:opacity-95"
              >
                <RotateCcw className="h-4 w-4" />
                Return to Analyzer
              </button>
              <button
                type="button"
                onClick={() => {
                  try {
                    localStorage.removeItem('decepta_detections')
                  } catch {
                    // ignore
                  }
                  window.location.reload()
                }}
                className="inline-flex items-center gap-2 rounded-xl border border-brand-border bg-brand-card2 px-4 py-2 text-sm font-medium text-brand-text hover:opacity-90"
              >
                Reset Cached History
              </button>
            </div>
          </div>
        </div>
      )
    }

    return this.props.children
  }
}
