// What: This file implements the AuthLayout module in frontend/src/layouts/AuthLayout.tsx.
// How: Renders a calm, distraction-free authentication container with subtle surface contrast.
// Input: Outlet child route.
// Output: Centered auth layout wrapper.

import { Outlet } from 'react-router-dom'

export const AuthLayout = () => (
  <div className="relative flex min-h-screen items-center justify-center overflow-hidden bg-brand-bg px-4 py-12">
    <div className="pointer-events-none absolute inset-0 bg-grid-overlay opacity-40" />
    <div className="relative w-full max-w-md animate-fade-in">
      <Outlet />
    </div>
  </div>
)
