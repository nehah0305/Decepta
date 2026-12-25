// What: This file implements the Detect module in frontend/src/pages/Detect.tsx.
// How: Coordinates file selection, live inference execution, error display, and immediate forensic summary.
// Input: Selected media file, modality tab, and stored user default settings.
// Output: Interactive forensic analyzer page on a clean light clinical studio layout.

import { AlertCircle, ArrowRight, CheckCircle2, Cpu, Play, RefreshCw, ShieldAlert, Video, Volume2 } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { FileUploader } from '../components/ui/FileUploader'
import { Progress } from '../components/ui/Progress'
import { Tabs } from '../components/ui/Tabs'
import { DEFAULT_SETTINGS, getSafeStorageItem } from '../data/mockData'
import { useDetection } from '../hooks/useDetection'
import { useToast } from '../hooks/useToast'
import type { DetectionType, SettingsState } from '../types'

const getDefaultTab = (): DetectionType => {
  try {
    const stored = getSafeStorageItem('settings')
    if (stored) {
      const parsed = JSON.parse(stored) as Partial<SettingsState>
      if (parsed.defaultDetectionType === 'audio' || parsed.defaultDetectionType === 'video') {
        return parsed.defaultDetectionType
      }
    }
  } catch {
    // ignore
  }
  return DEFAULT_SETTINGS.defaultDetectionType
}

export const Detect = () => {
  const [tab, setTab] = useState<DetectionType>(getDefaultTab)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const { status, progress, errorMessage, runDetection, currentResult, resetStatus } = useDetection()
  const { showToast } = useToast()

  const handleQuickSampleSelect = async (sampleName: string, sampleUrl: string) => {
    try {
      const resp = await fetch(sampleUrl)
      if (resp.ok) {
        const blob = await resp.blob()
        const file = new File([blob], sampleName, {
          type: tab === 'audio' ? 'audio/wav' : 'video/mp4',
        })
        setSelectedFile(file)
        resetStatus()
        return
      }
    } catch {
      // Fallback below if sample asset is unavailable
    }
    const fallbackFile = new File(['sample'], sampleName, {
      type: tab === 'audio' ? 'audio/wav' : 'video/mp4',
    })
    setSelectedFile(fallbackFile)
    resetStatus()
  }

  const handleScan = async () => {
    if (!selectedFile) return
    try {
      const result = await runDetection(selectedFile, tab)
      showToast({
        title: 'Forensic scan complete',
        description: `${result.fileName}: ${result.verdict} (${result.confidence.toFixed(1)}%)`,
        variant: 'success',
      })
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Unable to complete detection.'
      showToast({
        title: 'Detection failed',
        description: message,
        variant: 'error',
      })
    }
  }

  const isFake =
    currentResult && (currentResult.verdict === 'DEEPFAKE' || (currentResult.result || '').includes('FAKE'))

  return (
    <div className="space-y-6 animate-fade-in">
      <header className="space-y-1.5">
        <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
          Forensic Inspection Engine
        </p>
        <h1 className="text-2xl sm:text-3xl font-display font-bold text-slate-900">
          Deepfake Analyzer
        </h1>
        <p className="text-sm text-slate-600">
          Upload media or load a reference sample to run spatial, temporal, and acoustic verification.
        </p>
      </header>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 sm:p-7 space-y-6 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-200 pb-5">
          <Tabs
            value={tab}
            onChange={(value) => {
              setTab(value)
              setSelectedFile(null)
              resetStatus()
            }}
            items={[
              { label: 'Video Analysis', value: 'video' },
              { label: 'Audio Stream Audit', value: 'audio' },
            ]}
          />

          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[11px] text-slate-500 font-semibold uppercase tracking-wider">
              Samples:
            </span>
            {tab === 'video' ? (
              <>
                <button
                  type="button"
                  onClick={() =>
                    handleQuickSampleSelect(
                      'DFD_Manipulated_Sequence_042.mp4',
                      '/samples/video/DFD_Manipulated_Sequence_042.mp4',
                    )
                  }
                  className="px-3 py-1.5 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs font-medium hover:bg-rose-100 transition-colors"
                >
                  Fake Sample
                </button>
                <button
                  type="button"
                  onClick={() =>
                    handleQuickSampleSelect(
                      'DFD_Original_Sequence_018.mp4',
                      '/samples/video/DFD_Original_Sequence_018.mp4',
                    )
                  }
                  className="px-3 py-1.5 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700 text-xs font-medium hover:bg-emerald-100 transition-colors"
                >
                  Real Sample
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() =>
                    handleQuickSampleSelect(
                      'LAVDF_Synthetic_Voice_042.wav',
                      '/samples/audio/LAVDF_Synthetic_Voice_042.wav',
                    )
                  }
                  className="px-3 py-1.5 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs font-medium hover:bg-rose-100 transition-colors inline-flex items-center gap-1.5"
                >
                  <Volume2 className="h-3.5 w-3.5" />
                  Synthetic Voice
                </button>
                <button
                  type="button"
                  onClick={() =>
                    handleQuickSampleSelect(
                      'LAVDF_Genuine_Speech_018.wav',
                      '/samples/audio/LAVDF_Genuine_Speech_018.wav',
                    )
                  }
                  className="px-3 py-1.5 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700 text-xs font-medium hover:bg-emerald-100 transition-colors inline-flex items-center gap-1.5"
                >
                  <Volume2 className="h-3.5 w-3.5" />
                  Genuine Speech
                </button>
              </>
            )}
          </div>
        </div>

        <div className="flex items-center justify-between gap-3 px-4 py-2.5 rounded-xl bg-slate-50 border border-slate-200 text-xs">
          <div className="flex items-center gap-2 text-slate-600 min-w-0">
            {tab === 'video' ? (
              <Video className="h-4 w-4 shrink-0 text-indigo-600" />
            ) : (
              <Volume2 className="h-4 w-4 shrink-0 text-indigo-600" />
            )}
            <span className="font-medium text-slate-900 shrink-0">Active Pipeline:</span>
            <span className="truncate">
              {tab === 'video'
                ? 'ResNet-50 Stage B (Dual-Checkpoint) + Acoustic Transformer'
                : 'Acoustic Transformer (68 Descriptors + KernelSHAP)'}
            </span>
          </div>
          <span className="font-mono text-indigo-600 font-semibold hidden sm:inline shrink-0">
            {tab === 'video' ? '95.03% AUC' : '97.23% AUC'}
          </span>
        </div>

        <FileUploader
          acceptType={tab}
          file={selectedFile}
          onFileSelect={(file) => {
            setSelectedFile(file)
            resetStatus()
          }}
        />

        {status === 'error' && errorMessage ? (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 flex items-start gap-3 text-xs text-rose-900">
            <AlertCircle className="h-4 w-4 text-rose-600 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="font-semibold">Inference Error</p>
              <p className="text-rose-800 leading-relaxed">{errorMessage}</p>
            </div>
          </div>
        ) : null}

        {(status === 'uploading' || status === 'processing' || status === 'completed') && (
          <div className="space-y-3.5 rounded-xl border border-slate-200 bg-slate-50 p-5">
            <div className="flex items-center justify-between text-xs font-medium">
              <div className="flex items-center gap-2.5 text-slate-900">
                <RefreshCw
                  className={`h-4 w-4 text-indigo-600 ${status !== 'completed' ? 'animate-spin' : ''}`}
                />
                <span>
                  {tab === 'video' ? (
                    <>
                      {status === 'uploading' && 'Uploading media and initializing frame decoder...'}
                      {status === 'processing' && progress < 50 && 'Aligning facial landmarks and audio track...'}
                      {status === 'processing' && progress >= 50 && 'Running ResNet-50 and temporal consistency checks...'}
                      {status === 'completed' && 'Multimodal forensic scan complete'}
                    </>
                  ) : (
                    <>
                      {status === 'uploading' && 'Uploading and framing 16 kHz audio stream...'}
                      {status === 'processing' && progress < 50 && 'Extracting 68 acoustic descriptors...'}
                      {status === 'processing' && progress >= 50 && 'Computing Acoustic Transformer & KernelSHAP scores...'}
                      {status === 'completed' && 'Acoustic audit complete'}
                    </>
                  )}
                </span>
              </div>
              <span className="font-mono text-indigo-600 font-semibold">{progress}%</span>
            </div>

            <Progress value={progress} />

            <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5 pt-1">
              {(tab === 'video'
                ? ['Frame Sampling', 'MTCNN Alignment', 'ResNet-50 Pass', 'Multimodal Verdict']
                : ['16 kHz Framing', '68 Descriptors', 'Transformer Pass', 'KernelSHAP Audit']
              ).map((label, index) => {
                const threshold = (index + 1) * 25
                const reached = progress >= threshold
                return (
                  <div
                    key={label}
                    className={`px-3 py-2 rounded-lg border text-xs ${
                      reached
                        ? 'bg-indigo-50 border-indigo-200 text-indigo-800 font-medium'
                        : 'bg-white border-slate-200 text-slate-500'
                    }`}
                  >
                    {reached ? '✓ ' : ''}
                    {label}
                  </div>
                )
              })}
            </div>
          </div>
        )}

        <Button
          type="button"
          disabled={!selectedFile || status === 'uploading' || status === 'processing'}
          onClick={handleScan}
          className="w-full py-3 text-sm font-semibold"
        >
          {status === 'uploading' || status === 'processing'
            ? 'Running Forensic Scan...'
            : tab === 'audio'
            ? 'Start Audio Deepfake Audit'
            : 'Start Deepfake Detection'}
          {status !== 'uploading' && status !== 'processing' && <Play className="h-4 w-4 fill-current" />}
        </Button>
      </div>

      {currentResult ? (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 sm:p-7 space-y-5 shadow-xs animate-fade-in">
          <div className="flex items-center justify-between gap-4 flex-wrap">
            <div className="flex items-center gap-3">
              <div
                className={`p-2.5 rounded-xl border ${
                  isFake
                    ? 'bg-rose-50 border-rose-200 text-rose-600'
                    : 'bg-emerald-50 border-emerald-200 text-emerald-600'
                }`}
              >
                {isFake ? <ShieldAlert className="h-5 w-5" /> : <CheckCircle2 className="h-5 w-5" />}
              </div>
              <div>
                <p className="text-[11px] uppercase tracking-wider font-semibold text-slate-500">
                  {currentResult.fileType.toUpperCase()} Classification Verdict
                </p>
                <h2 className="text-xl font-display font-bold text-slate-900 mt-0.5">
                  {isFake ? 'Deepfake Manipulation Detected' : 'Media Verified Authentic'}
                </h2>
              </div>
            </div>
            <Badge label={isFake ? 'DEEPFAKE' : 'GENUINE'} tone={isFake ? 'error' : 'success'} />
          </div>

          <div className="grid gap-3.5 sm:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-1">
              <p className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">Verdict</p>
              <p className="text-base font-semibold text-slate-900">{currentResult.result}</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-1">
              <p className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">Confidence</p>
              <p className="text-base font-mono font-semibold text-indigo-600">
                {currentResult.confidence.toFixed(1)}%
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-1">
              <p className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">Model Engine</p>
              <p className="text-xs font-medium text-slate-600 truncate" title={currentResult.modelVersion}>
                {currentResult.modelVersion}
              </p>
            </div>
          </div>

          <Link to={`/analysis/${currentResult.id}`} className="block">
            <Button variant="secondary" leftIcon={<Cpu className="h-4 w-4" />} className="w-full py-3">
              Inspect Full Forensic Report
              <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        </div>
      ) : null}
    </div>
  )
}
