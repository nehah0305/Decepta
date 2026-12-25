// What: This file implements the Login module in frontend/src/pages/Login.tsx.
// How: Validates email/password inputs and signs in to the local forensic workspace.
// Input: User email and password form submission.
// Output: Clean authentication card on light surface.

import type { FormEvent } from 'react'
import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ArrowRight, ShieldCheck } from 'lucide-react'
import { Button } from '../components/ui/Button'
import { Input } from '../components/ui/Input'
import { useAuth } from '../hooks/useAuth'
import { useToast } from '../hooks/useToast'

export const Login = () => {
  const navigate = useNavigate()
  const { login } = useAuth()
  const { showToast } = useToast()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [loading, setLoading] = useState(false)

  const submit = async (event: FormEvent) => {
    event.preventDefault()

    const nextErrors: Record<string, string> = {}
    if (!email.trim()) nextErrors.email = 'Email is required.'
    if (!password) nextErrors.password = 'Password is required.'

    setErrors(nextErrors)
    if (Object.keys(nextErrors).length > 0) return

    setLoading(true)
    await login({ email, password })
    setLoading(false)

    showToast({ title: 'Signed in', description: 'Welcome to Decepta Forensics.', variant: 'success' })
    navigate('/detect')
  }

  return (
    <div className="w-full space-y-6 max-w-md mx-auto">
      <div className="space-y-2 text-center">
        <div className="flex justify-center mb-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-brand-charcoal text-brand-amber shadow-xs">
            <ShieldCheck className="h-6 w-6" />
          </div>
        </div>
        <h1 className="text-2xl font-display font-bold text-brand-text">Sign in to Decepta</h1>
        <p className="text-brand-subtle text-sm">Access the multimodal deepfake analysis suite</p>
      </div>

      <div className="rounded-2xl border border-brand-border bg-brand-card p-7 space-y-5 shadow-sm">
        <form className="space-y-4" onSubmit={submit} noValidate>
          <Input
            label="Email"
            type="email"
            placeholder="analyst@decepta.ai"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            error={errors.email}
            required
          />
          <Input
            label="Password"
            type="password"
            placeholder="••••••••"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            error={errors.password}
            required
          />

          <div className="flex justify-end">
            <button
              type="button"
              onClick={() =>
                showToast({
                  title: 'Local workspace access',
                  description: 'Enter any email and password to start a local research session.',
                  variant: 'info',
                })
              }
              className="text-xs text-brand-primary hover:underline font-medium"
            >
              Need access help?
            </button>
          </div>

          <Button type="submit" fullWidth disabled={loading} className="py-2.5">
            {loading ? 'Signing in...' : 'Sign In'}
            {!loading && <ArrowRight className="h-4 w-4" />}
          </Button>
        </form>

        <div className="border-t border-brand-border pt-4 text-center text-sm text-brand-muted">
          Don&apos;t have an account?{' '}
          <Link to="/register" className="text-brand-primary hover:underline font-medium">
            Create an Account
          </Link>
        </div>
      </div>
    </div>
  )
}
