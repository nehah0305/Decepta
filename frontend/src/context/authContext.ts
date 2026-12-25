// What: This file defines the AuthContext contract and React context instance.
// How: It separates context definition from component exports for clean React Fast Refresh.
// Input: AuthUser type and login/register/logout/updateProfile signatures.
// Output: Exported AuthContext and input interfaces.

import { createContext } from 'react'
import type { AuthUser } from '../types'

export interface RegisterInput {
  name: string
  email: string
  password: string
}

export interface LoginInput {
  email: string
  password: string
}

export interface AuthContextValue {
  user: AuthUser | null
  isAuthenticated: boolean
  login: (input: LoginInput) => Promise<void>
  register: (input: RegisterInput) => Promise<void>
  logout: () => void
  updateProfile: (input: Partial<AuthUser>) => void
}

export const AuthContext = createContext<AuthContextValue | null>(null)
