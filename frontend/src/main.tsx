// What: This file implements the main module in frontend/src/main.tsx.
// How: It mounts the React application wrapped in Router, Toast, Auth, and Detection providers.
// Input: Root DOM element (#root).
// Output: Mounted React application.

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App'
import { AuthProvider } from './context/AuthProvider'
import { DetectionProvider } from './context/DetectionProvider'
import { ToastProvider } from './context/ToastProvider'
import './index.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <ToastProvider>
        <AuthProvider>
          <DetectionProvider>
            <App />
          </DetectionProvider>
        </AuthProvider>
      </ToastProvider>
    </BrowserRouter>
  </StrictMode>,
)
