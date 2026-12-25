// What: This file implements the Register module in frontend/src/pages/Register.tsx.
// How: Validates registration fields and creates a local session profile on light surfaces.
// Input: Name, email, password, and password confirmation.
// Output: Clean account registration card.

import type { FormEvent } from 'react'
import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ArrowRight, ShieldCheck } from 'lucide-react'
import { Button } from '../components/ui/Button'
import { Input } from '../components/ui/Input'
import { useAuth } from '../hooks/useAuth'
import { useToast } from '../hooks/useToast'

export const Register = () => {
  const { register } = useAuth()
  const navigate = useNavigate()
  const { showToast } = useToast()
  const [form, setForm] = useState({ name: '', email: '', password: '', confirmPassword: '' })
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [loading, setLoading] = useState(false)

  const submit = async (event: FormEvent) => {
    event.preventDefault()

    const nextErrors: Record<string, string> = {}

    if (!form.name.trim()) nextErrors.name = 'Name is required.'
    if (!form.email.trim()) nextErrors.email = 'Email is required.'
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.email)) nextErrors.email = 'Enter a valid email.'
    if (form.password.length < 8) nextErrors.password = 'Password must be at least 8 characters.'
    if (form.password !== form.confirmPassword) {
      nextErrors.confirmPassword = 'Passwords do not match.'
    }

    setErrors(nextErrors)
    if (Object.keys(nextErrors).length) return

    setLoading(true)
    await register({ name: form.name, email: form.email, password: form.password })
    setLoading(false)

    showToast({ title: 'Account created', description: 'Your profile is ready.', variant: 'success' })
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
        <h1 className="text-2xl font-display font-bold text-brand-text">Create Account</h1>
        <p className="text-brand-subtle text-sm">Set up your workspace for media authenticity audits</p>
      </div>

      <div className="rounded-2xl border border-brand-border bg-brand-card p-7 space-y-5 shadow-sm">
        <form className="space-y-4" onSubmit={submit} noValidate>
          <Input
            label="Full Name"
            value={form.name}
            onChange={(event) => setForm((prev) => ({ ...prev, name: event.target.value }))}
            error={errors.name}
            required
          />
          <Input
            label="Email"
            type="email"
            value={form.email}
            onChange={(event) => setForm((prev) => ({ ...prev, email: event.target.value }))}
            error={errors.email}
            required
          />
          <Input
            label="Password"
            type="password"
            value={form.password}
            onChange={(event) => setForm((prev) => ({ ...prev, password: event.target.value }))}
            error={errors.password}
            required
          />
          <Input
            label="Confirm Password"
            type="password"
            value={form.confirmPassword}
            onChange={(event) => setForm((prev) => ({ ...prev, confirmPassword: event.target.value }))}
            error={errors.confirmPassword}
            required
          />

          <Button type="submit" fullWidth disabled={loading} className="py-2.5">
            {loading ? 'Creating Account...' : 'Create Account'}
            {!loading && <ArrowRight className="h-4 w-4" />}
          </Button>
        </form>

        <div className="border-t border-brand-border pt-4 text-center text-sm text-brand-muted">
          Already have an account?{' '}
          <Link to="/login" className="text-brand-primary hover:underline font-medium">
            Sign in
          </Link>
        </div>
      </div>
    </div>
  )
}
