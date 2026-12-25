// What: This file defines the DetectionContext contract in frontend/src/context/detectionContext.ts.
// How: It separates context definition from DetectionProvider for clean Fast Refresh.
// Input: DetectionRecord, DetectionStatus, DetectionType types.
// Output: Exported DetectionContext and DetectionContextValue.

import { createContext } from 'react'
import type { DetectionRecord, DetectionStatus, DetectionType } from '../types'

export interface DetectionContextValue {
  detections: DetectionRecord[]
  status: DetectionStatus
  progress: number
  errorMessage: string | null
  currentResult: DetectionRecord | null
  runDetection: (file: File, type: DetectionType) => Promise<DetectionRecord>
  getDetectionById: (id: string) => DetectionRecord | null
  deleteDetection: (id: string) => void
  clearDetections: () => void
  resetStatus: () => void
}

export const DetectionContext = createContext<DetectionContextValue | null>(null)
