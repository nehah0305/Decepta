// What: This file implements the AuthProvider component in frontend/src/context/AuthProvider.tsx.
// How: It persists user session and profile state in localStorage and provides auth actions.
// Input: Child React nodes.
// Output: AuthContext.Provider wrapping the application tree.

import { useCallback, useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { STORAGE_KEYS, getSafeStorageItem } from '../data/mockData'
import type { AuthUser } from '../types'
import { generateUniqueId } from '../utils/id'
import { AuthContext } from './authContext'
import type { LoginInput, RegisterInput } from './authContext'

const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms))

export const AuthProvider = ({ children }: { children: ReactNode }) => {
  const [user, setUser] = useState<AuthUser | null>(() => {
    try {
      const stored = getSafeStorageItem('auth')
      return stored ? (JSON.parse(stored) as AuthUser) : null
    } catch {
      return null
    }
  })

  const persist = useCallback((nextUser: AuthUser | null) => {
    try {
      if (nextUser) {
        localStorage.setItem(STORAGE_KEYS.auth, JSON.stringify(nextUser))
        localStorage.setItem(STORAGE_KEYS.profile, JSON.stringify(nextUser))
      } else {
        localStorage.removeItem(STORAGE_KEYS.auth)
      }
    } catch {
      // ignore
    }
  }, [])

  const register = useCallback(
    async ({ name, email }: RegisterInput) => {
      await wait(450)
      const nextUser: AuthUser = {
        id: generateUniqueId('usr'),
        name: name.trim(),
        email: email.trim(),
        username: name.trim().toLowerCase().replace(/\s+/g, '_'),
      }
      setUser(nextUser)
      persist(nextUser)
    },
    [persist],
  )

  const login = useCallback(
    async ({ email }: LoginInput) => {
      await wait(350)
      const cleanEmail = email.trim()
      const derivedName = cleanEmail
        .split('@')[0]
        .replace(/[._-]+/g, ' ')
        .replace(/\b\w/g, (c) => c.toUpperCase())
      let nextUser: AuthUser
      try {
        const profile = getSafeStorageItem('profile')
        if (profile) {
          const parsed = JSON.parse(profile) as AuthUser
          nextUser = {
            ...parsed,
            email: cleanEmail || parsed.email,
          }
        } else {
          nextUser = {
            id: generateUniqueId('usr'),
            name: derivedName || 'Forensic Analyst',
            email: cleanEmail,
            username: (cleanEmail.split('@')[0] || 'analyst').toLowerCase(),
          }
        }
      } catch {
        nextUser = {
          id: generateUniqueId('usr'),
          name: derivedName || 'Forensic Analyst',
          email: cleanEmail,
          username: (cleanEmail.split('@')[0] || 'analyst').toLowerCase(),
        }
      }

      setUser(nextUser)
      persist(nextUser)
    },
    [persist],
  )

  const updateProfile = useCallback(
    (input: Partial<AuthUser>) => {
      setUser((current) => {
        if (!current) {
          return null
        }
        const nextUser = { ...current, ...input }
        persist(nextUser)
        return nextUser
      })
    },
    [persist],
  )

  const logout = useCallback(() => {
    setUser(null)
    persist(null)
  }, [persist])

  const value = useMemo(
    () => ({
      user,
      isAuthenticated: Boolean(user),
      login,
      register,
      logout,
      updateProfile,
    }),
    [login, logout, register, updateProfile, user],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
