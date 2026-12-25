// What: This file defines the useAuth hook in frontend/src/hooks/useAuth.ts.
// How: It consumes AuthContext and enforces provider usage.
// Input: None.
// Output: Authenticated user state and auth action handlers.

import { useContext } from 'react'
import { AuthContext } from '../context/authContext'

export const useAuth = () => {
  const context = useContext(AuthContext)
  if (!context) {
    throw new Error('useAuth must be used inside AuthProvider')
  }

  return context
}
