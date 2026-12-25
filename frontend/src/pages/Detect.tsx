// What: This file implements the Detect module in frontend/src/pages/Detect.tsx.
// How: Coordinates file selection, live inference execution, error display, and immediate forensic summary.
// Input: Selected media file, modality tab, and stored user default settings.
// Output: Interactive forensic analyzer page.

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
    currentResult && (currentResult.verdict === 'DEEPFAKE' || currentResult.result.includes('FAKE'))

  return (
    <div className="space-y-6 animate-fade-in">
      <header className="space-y-1.5">
        <p className="text-xs font-semibold uppercase tracking-wider text-brand-bright">
          Forensic Inspection Engine
        </p>
        <h1 className="text-2xl sm:text-3xl font-display font-bold text-brand-text">
          Deepfake Analyzer
        </h1>
        <p className="text-sm text-brand-subtle">
          Upload media or load a reference sample to run spatial, temporal, and acoustic verification.
        </p>
      </header>

      {/* Main Scanner Card */}
      <div className="rounded-2xl border border-brand-border bg-brand-card p-6 sm:p-7 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-brand-border pb-5">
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
            <span className="text-[11px] text-brand-muted font-semibold uppercase tracking-wider">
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
                  className="px-3 py-1.5 rounded-lg bg-rose-500/10 border border-rose-500/25 text-rose-300 text-xs font-medium hover:bg-rose-500/20 transition-colors"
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
                  className="px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/25 text-emerald-300 text-xs font-medium hover:bg-emerald-500/20 transition-colors"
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
                  className="px-3 py-1.5 rounded-lg bg-rose-500/10 border border-rose-500/25 text-rose-300 text-xs font-medium hover:bg-rose-500/20 transition-colors inline-flex items-center gap-1.5"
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
                  className="px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/25 text-emerald-300 text-xs font-medium hover:bg-emerald-500/20 transition-colors inline-flex items-center gap-1.5"
                >
                  <Volume2 className="h-3.5 w-3.5" />
                  Genuine Speech
                </button>
              </>
            )}
          </div>
        </div>

        {/* Active Model Info Bar */}
        <div className="flex items-center justify-between gap-3 px-4 py-2.5 rounded-xl bg-brand-surface border border-brand-border text-xs">
          <div className="flex items-center gap-2 text-brand-subtle min-w-0">
            {tab === 'video' ? (
              <Video className="h-4 w-4 shrink-0 text-brand-bright" />
            ) : (
              <Volume2 className="h-4 w-4 shrink-0 text-brand-bright" />
            )}
            <span className="font-medium text-brand-text shrink-0">Active Pipeline:</span>
            <span className="truncate">
              {tab === 'video'
                ? 'ResNet-50 Stage B (Dual-Checkpoint) + Acoustic Transformer'
                : 'Acoustic Transformer (68 Descriptors + KernelSHAP)'}
            </span>
          </div>
          <span className="font-mono text-brand-bright font-medium hidden sm:inline shrink-0">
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

        {/* Error Alert */}
        {status === 'error' && errorMessage ? (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 flex items-start gap-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="font-semibold">Inference Error</p>
              <p className="text-rose-200/85 leading-relaxed">{errorMessage}</p>
            </div>
          </div>
        ) : null}

        {/* Pipeline Progress */}
        {(status === 'uploading' || status === 'processing' || status === 'completed') && (
          <div className="space-y-3.5 rounded-xl border border-brand-border bg-brand-surface p-5">
            <div className="flex items-center justify-between text-xs font-medium">
              <div className="flex items-center gap-2.5 text-brand-text">
                <RefreshCw
                  className={`h-4 w-4 text-brand-bright ${status !== 'completed' ? 'animate-spin' : ''}`}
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
              <span className="font-mono text-brand-bright font-semibold">{progress}%</span>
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
                        ? 'bg-teal-500/10 border-teal-500/25 text-brand-text'
                        : 'bg-brand-card border-brand-border text-brand-muted'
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

      {/* Immediate Verdict Summary */}
      {currentResult ? (
        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 sm:p-7 space-y-5 animate-fade-in">
          <div className="flex items-center justify-between gap-4 flex-wrap">
            <div className="flex items-center gap-3">
              <div
                className={`p-2.5 rounded-xl border ${
                  isFake
                    ? 'bg-rose-500/10 border-rose-500/25 text-rose-400'
                    : 'bg-emerald-500/10 border-emerald-500/25 text-emerald-400'
                }`}
              >
                {isFake ? <ShieldAlert className="h-5 w-5" /> : <CheckCircle2 className="h-5 w-5" />}
              </div>
              <div>
                <p className="text-[11px] uppercase tracking-wider font-semibold text-brand-muted">
                  {currentResult.fileType.toUpperCase()} Classification Verdict
                </p>
                <h2 className="text-xl font-display font-bold text-brand-text mt-0.5">
                  {isFake ? 'Deepfake Manipulation Detected' : 'Media Verified Authentic'}
                </h2>
              </div>
            </div>
            <Badge
              label={isFake ? 'DEEPFAKE' : 'GENUINE'}
              tone={isFake ? 'error' : 'success'}
            />
          </div>

          <div className="grid gap-3.5 sm:grid-cols-3">
            <div className="rounded-xl border border-brand-border bg-brand-surface p-4 space-y-1">
              <p className="text-[11px] uppercase tracking-wider text-brand-muted font-medium">Verdict</p>
              <p className="text-base font-semibold text-brand-text">{currentResult.result}</p>
            </div>
            <div className="rounded-xl border border-brand-border bg-brand-surface p-4 space-y-1">
              <p className="text-[11px] uppercase tracking-wider text-brand-muted font-medium">Confidence</p>
              <p className="text-base font-mono font-semibold text-brand-bright">
                {currentResult.confidence.toFixed(1)}%
              </p>
            </div>
            <div className="rounded-xl border border-brand-border bg-brand-surface p-4 space-y-1">
              <p className="text-[11px] uppercase tracking-wider text-brand-muted font-medium">Model Engine</p>
              <p className="text-xs font-medium text-brand-subtle truncate" title={currentResult.modelVersion}>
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
