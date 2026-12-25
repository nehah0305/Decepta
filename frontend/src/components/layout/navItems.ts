// What: This file defines navigation configuration items for Sidebar and MobileNav.
// How: Keeping navigation arrays in a separate non-component module satisfies Fast Refresh lint rules.
// Input: Lucide icon references and route paths.
// Output: Exported primaryNav, secondaryNav arrays, and NavItem type.

import { BarChart3, History, House, Layers, Settings, User } from 'lucide-react'

export interface NavItem {
  label: string
  to: string
  icon: typeof House
}

export const primaryNav: NavItem[] = [
  { label: 'Deepfake Analyzer', to: '/detect', icon: House },
  { label: 'History & Audit Logs', to: '/history', icon: History },
  { label: 'Latest Report', to: '/analysis/latest', icon: BarChart3 },
  { label: 'Research & Benchmarks', to: '/models', icon: Layers },
]

export const secondaryNav: NavItem[] = [
  { label: 'System Settings', to: '/settings', icon: Settings },
  { label: 'User Profile', to: '/user', icon: User },
]
