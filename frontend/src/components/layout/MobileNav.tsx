// What: This file implements the MobileNav module in frontend/src/components/layout/MobileNav.tsx.
// How: Provides a compact collapsible header menu on smaller viewports.
// Input: Navigation routes from ./navItems.
// Output: Mobile responsive header and drawer navigation.

import { Menu, ShieldCheck, X } from 'lucide-react'
import { useState } from 'react'
import { NavLink } from 'react-router-dom'
import { primaryNav, secondaryNav } from './navItems'

export const MobileNav = () => {
  const [open, setOpen] = useState(false)

  return (
    <header className="sticky top-0 z-30 border-b border-brand-border bg-brand-card/95 px-4 py-3 backdrop-blur lg:hidden">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="grid h-7 w-7 place-items-center rounded-lg bg-brand-charcoal">
            <ShieldCheck className="h-4 w-4 text-brand-amber" />
          </div>
          <p className="text-sm font-semibold tracking-tight text-brand-text">Decepta</p>
        </div>
        <button
          type="button"
          className="rounded-lg border border-brand-border bg-brand-bg p-2 text-brand-text"
          aria-label="Toggle navigation menu"
          onClick={() => setOpen((prev) => !prev)}
        >
          {open ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
        </button>
      </div>

      {open ? (
        <nav className="mt-3 space-y-1">
          {[...primaryNav, ...secondaryNav].map(({ label, to, icon: Icon }) => (
            <NavLink
              key={label}
              to={to}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors ${
                  isActive
                    ? 'bg-brand-primary-soft text-brand-primary font-medium'
                    : 'text-brand-subtle hover:bg-brand-card2/70'
                }`
              }
              onClick={() => setOpen(false)}
            >
              <Icon className="h-4 w-4" />
              {label}
            </NavLink>
          ))}
        </nav>
      ) : null}
    </header>
  )
}
