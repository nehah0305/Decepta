// What: This file defines the useDetection hook in frontend/src/hooks/useDetection.ts.
// How: It consumes DetectionContext and verifies provider usage.
// Input: None.
// Output: Detection records, inference status, and detection control functions.

import { useContext } from 'react'
import { DetectionContext } from '../context/detectionContext'

export const useDetection = () => {
  const context = useContext(DetectionContext)
  if (!context) {
    throw new Error('useDetection must be used inside DetectionProvider')
  }

  return context
}
