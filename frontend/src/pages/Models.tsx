// What: This file implements the Models module in frontend/src/pages/Models.tsx.
// How: Presents the upgraded Research & Benchmarks dashboard with KPI cards, branch architectures, interactive domain visualizers, ablation matrix, and dataset split provenance.
// Input: Selected feature domain tab state.
// Output: Upgraded Research & Benchmarks page styled in the 4-color Decepta palette.

import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  Award,
  Database,
  Layers,
  ShieldCheck,
  Sparkles,
  Video,
  Volume2,
} from 'lucide-react'
import { AblationTable } from '../components/analysis/AblationTable'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'

const domainTabs = [
  ['spatial', 'Spatial RGB'],
  ['fft', '2D FFT Spectrum'],
  ['temporal', 'Temporal Motion'],
  ['acoustic', 'Acoustic SHAP'],
] as const

type DomainTab = (typeof domainTabs)[number][0]

const fftGridIntensity = [
  1, 2, 1, 3,
  2, 4, 3, 2,
  1, 3, 4, 2,
  3, 2, 1, 1,
]

const temporalBars = [
  { frame: 'F1', mse: 28, spike: false },
  { frame: 'F4', mse: 34, spike: false },
  { frame: 'F8', mse: 31, spike: false },
  { frame: 'F12', mse: 76, spike: true },
  { frame: 'F16', mse: 84, spike: true },
  { frame: 'F20', mse: 39, spike: false },
  { frame: 'F24', mse: 29, spike: false },
  { frame: 'F28', mse: 33, spike: false },
]

export const Models = () => {
  const [activeTab, setActiveTab] = useState<DomainTab>('spatial')

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header Banner */}
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-brand-border pb-5">
        <div className="space-y-1.5">
          <p className="text-xs font-semibold uppercase tracking-wider text-brand-primary">
            Research &amp; Multi-Branch Benchmarks
          </p>
          <h1 className="text-2xl sm:text-3xl font-display font-bold text-brand-text">
            Model Architecture &amp; Benchmark Suite
          </h1>
          <p className="text-sm text-brand-subtle max-w-2xl">
            Validated metrics across visual spatial detection, 68-descriptor acoustic speech forensics, and bidirectional cross-attention fusion.
          </p>
        </div>

        <Link to="/detect" className="shrink-0">
          <Button variant="primary" className="text-xs px-4 py-2.5">
            Run Live Inference
            <ArrowRight className="h-3.5 w-3.5" />
          </Button>
        </Link>
      </header>

      {/* Executive KPI Comparison Strip */}
      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-brand-charcoal bg-brand-charcoal p-5 text-white shadow-xs space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="uppercase tracking-wider font-semibold text-white/70">Multimodal SOTA</span>
            <Award className="h-4 w-4 text-brand-amber" />
          </div>
          <p className="text-2xl sm:text-3xl font-display font-bold text-white">99.32%</p>
          <p className="text-xs text-white/75">
            Cross-Attention Fusion • 99.55% Precision • 4.9M Params
          </p>
        </div>

        <div className="rounded-2xl border border-brand-border-glow bg-brand-card p-5 shadow-xs space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="uppercase tracking-wider font-semibold text-brand-muted">Visual Champion</span>
            <Video className="h-4 w-4 text-brand-primary" />
          </div>
          <p className="text-2xl sm:text-3xl font-display font-bold text-brand-primary">95.03%</p>
          <p className="text-xs text-brand-subtle">
            ResNet-50 Stage B (DFD) • 99.70% Precision • 94.23% F1
          </p>
        </div>

        <div className="rounded-2xl border border-brand-amber-border bg-brand-card p-5 shadow-xs space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="uppercase tracking-wider font-semibold text-brand-muted">Audio Champion</span>
            <Volume2 className="h-4 w-4 text-brand-amber-deep" />
          </div>
          <p className="text-2xl sm:text-3xl font-display font-bold text-brand-amber-deep">97.23%</p>
          <p className="text-xs text-brand-subtle">
            Acoustic Transformer (LAV-DF) • 97.25% Precision • 286K
          </p>
        </div>

        <div className="rounded-2xl border border-brand-border bg-brand-card p-5 shadow-xs space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="uppercase tracking-wider font-semibold text-brand-muted">False-Alarm Guard</span>
            <ShieldCheck className="h-4 w-4 text-brand-primary" />
          </div>
          <p className="text-2xl sm:text-3xl font-display font-bold text-brand-text">98.08%</p>
          <p className="text-xs text-brand-subtle">
            Epoch 18 Validation Specificity on Real Capture Footage
          </p>
        </div>
      </section>

      {/* Active Architecture Cards */}
      <div className="grid gap-5 lg:grid-cols-3">
        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5 flex flex-col justify-between shadow-xs">
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-primary-soft border border-brand-border-glow text-brand-primary text-xs font-medium">
                <Video className="h-3.5 w-3.5" /> Visual Branch
              </span>
              <span className="text-xs font-mono text-brand-muted">DFD 30 Epochs</span>
            </div>
            <h2 className="text-lg font-display font-bold text-brand-text">
              ResNet-50 Stage B (Dual-Checkpoint)
            </h2>
            <p className="text-brand-subtle text-xs leading-relaxed">
              Combines a high-specificity Epoch 18 anchor (98.08% validation specificity) with a latent Epoch 21 face-swap checkpoint and inter-frame MSE verification across MTCNN crops.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-center">
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">ROC-AUC</p>
              <p className="text-base font-mono font-bold text-brand-primary">95.03%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">Precision</p>
              <p className="text-base font-mono font-bold text-brand-text">99.70%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">F1-Score</p>
              <p className="text-base font-mono font-bold text-brand-text">94.23%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">Params</p>
              <p className="text-base font-mono font-bold text-brand-text">23.5M</p>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5 flex flex-col justify-between shadow-xs">
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-amber-soft border border-brand-amber-border text-brand-amber-deep text-xs font-medium">
                <Volume2 className="h-3.5 w-3.5" /> Audio Branch
              </span>
              <span className="text-xs font-mono text-brand-muted">LAV-DF Test Split</span>
            </div>
            <h2 className="text-lg font-display font-bold text-brand-text">
              Acoustic Transformer (68-Descriptor)
            </h2>
            <p className="text-brand-subtle text-xs leading-relaxed">
              2-layer Transformer encoder with attention pooling over 68 descriptors (20 MFCCs, deltas, double-deltas, F0 pitch, spectral rolloff, ZCR, and energy) plus KernelSHAP attribution.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-center">
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">ROC-AUC</p>
              <p className="text-base font-mono font-bold text-brand-amber-deep">97.23%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">Precision</p>
              <p className="text-base font-mono font-bold text-brand-text">97.25%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">Accuracy</p>
              <p className="text-base font-mono font-bold text-brand-text">91.42%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">Params</p>
              <p className="text-base font-mono font-bold text-brand-text">286.4K</p>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5 flex flex-col justify-between shadow-xs">
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-charcoal text-white text-xs font-medium">
                <Layers className="h-3.5 w-3.5 text-brand-amber" /> Multimodal Fusion
              </span>
              <span className="text-xs font-mono text-brand-muted">LAV-DF Joint</span>
            </div>
            <h2 className="text-lg font-display font-bold text-brand-text">
              Bidirectional Cross-Attention
            </h2>
            <p className="text-brand-subtle text-xs leading-relaxed">
              Cross-attends facial frame embeddings with synchronized acoustic speech tokens to capture lip-voice desynchronization and synthetic co-generation signatures.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-center">
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">ROC-AUC</p>
              <p className="text-base font-mono font-bold text-brand-charcoal">99.32%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">Precision</p>
              <p className="text-base font-mono font-bold text-brand-text">99.55%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">Accuracy</p>
              <p className="text-base font-mono font-bold text-brand-text">96.10%</p>
            </div>
            <div className="rounded-xl bg-brand-bg p-2.5 border border-brand-border">
              <p className="text-[10px] uppercase font-medium text-brand-muted">Params</p>
              <p className="text-base font-mono font-bold text-brand-text">4.9M</p>
            </div>
          </div>
        </div>
      </div>

      {/* Feature Representation Explorer */}
      <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-brand-border pb-4">
          <div>
            <h3 className="text-lg font-display font-bold text-brand-text">Feature Representation Explorer</h3>
            <p className="text-xs text-brand-subtle">
              Inspect how each forensic signal plane isolates manipulation artifacts.
            </p>
          </div>

          <div className="inline-flex items-center gap-1 bg-brand-bg p-1 rounded-xl border border-brand-border flex-wrap">
            {domainTabs.map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  activeTab === id
                    ? 'bg-brand-primary text-white shadow-xs'
                    : 'text-brand-subtle hover:text-brand-text'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-6 md:grid-cols-2 items-center">
          <div className="space-y-3.5">
            <Badge
              tone={activeTab === 'acoustic' ? 'warning' : 'success'}
              label={
                activeTab === 'spatial'
                  ? 'RGB Spatial Boundary Analysis'
                  : activeTab === 'fft'
                  ? '2D FFT Log-Magnitude Plane'
                  : activeTab === 'temporal'
                  ? 'Inter-Frame Variance Tracking'
                  : 'KernelSHAP Acoustic Attribution'
              }
            />
            <h4 className="text-lg font-display font-semibold text-brand-text">
              {activeTab === 'spatial' && 'Edge & Facial Contour Gradient Inspection'}
              {activeTab === 'fft' && 'High-Frequency Neural Upsampling Artifacts'}
              {activeTab === 'temporal' && 'Temporal Frame-to-Frame Morphing & Jitter'}
              {activeTab === 'acoustic' && '68-Descriptor Cepstral & Formant Attribution'}
            </h4>
            <p className="text-sm text-brand-subtle leading-relaxed">
              {activeTab === 'spatial' &&
                'Isolates localized spatial discontinuities where face-swapping generators blend synthetic facial textures with original neck and hairline regions.'}
              {activeTab === 'fft' &&
                'Inspects 2D Fast Fourier Transform log-magnitude spectra for periodic upsampling grid patterns absent in natural camera optics.'}
              {activeTab === 'temporal' &&
                'Measures consecutive aligned-face MSE and Laplacian sharpness across frames to distinguish true morphing warps from ordinary camera shake.'}
              {activeTab === 'acoustic' &&
                'Computes KernelSHAP attributions over 20 MFCCs, velocity/acceleration deltas, F0 pitch contour, and spectral rolloff to highlight vocoder synthesis.'}
            </p>

            <div className="rounded-xl bg-brand-bg p-3.5 border border-brand-border flex items-center justify-between text-xs">
              <span className="text-brand-subtle font-medium">Validated Benchmark ROC-AUC</span>
              <span
                className={`font-mono font-semibold ${
                  activeTab === 'acoustic' ? 'text-brand-amber-deep' : 'text-brand-primary'
                }`}
              >
                {activeTab === 'acoustic' ? '0.9723 (LAV-DF)' : '0.9503 (DFD)'}
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-brand-border bg-brand-bg p-5">
            <div className="h-60 rounded-lg bg-brand-card border border-brand-border flex flex-col items-center justify-center p-5 space-y-3">
              {activeTab === 'spatial' && (
                <>
                  <div className="relative h-32 w-32 rounded-2xl border border-brand-border bg-brand-bg flex items-center justify-center">
                    <div className="h-24 w-20 rounded-full border-2 border-dashed border-brand-amber bg-brand-amber-soft/70 flex items-center justify-center text-brand-amber-deep font-mono text-[10px] font-semibold text-center px-2">
                      Jawline / Seam Zone
                    </div>
                    <span className="absolute -top-2 -right-2 rounded-md bg-brand-charcoal px-1.5 py-0.5 font-mono text-[9px] text-white">
                      MTCNN
                    </span>
                  </div>
                  <p className="text-xs text-brand-subtle font-mono">Canonical 224×224 Aligned Crop</p>
                </>
              )}
              {activeTab === 'fft' && (
                <>
                  <div className="grid grid-cols-4 gap-2 p-3 rounded-lg bg-brand-bg border border-brand-border">
                    {fftGridIntensity.map((level, i) => (
                      <div
                        key={i}
                        className={`h-7 w-7 rounded border ${
                          level === 4
                            ? 'bg-brand-amber border-brand-amber-deep/40'
                            : level === 3
                            ? 'bg-brand-primary border-brand-primary'
                            : level === 2
                            ? 'bg-brand-primary/35 border-brand-border-glow'
                            : 'bg-brand-card2 border-brand-border'
                        }`}
                        title={`Sub-band intensity level ${level}`}
                      />
                    ))}
                  </div>
                  <p className="text-xs text-brand-subtle font-mono">
                    2D FFT Sub-Bands (Amber = Upsampling Harmonics)
                  </p>
                </>
              )}
              {activeTab === 'temporal' && (
                <div className="w-full space-y-3">
                  <div className="flex items-center justify-between text-xs font-mono text-brand-muted">
                    <span className="inline-flex items-center gap-1.5 text-brand-text font-semibold">
                      <Activity className="h-3.5 w-3.5 text-brand-primary" /> Consecutive Frame MSE
                    </span>
                    <span className="text-brand-amber-deep">Spike Flagged</span>
                  </div>
                  <div className="h-28 flex items-end justify-between gap-2 px-3 pt-4 pb-2 rounded-lg bg-brand-bg border border-brand-border">
                    {temporalBars.map((bar) => (
                      <div key={bar.frame} className="flex-1 flex flex-col items-center gap-1.5 h-full justify-end">
                        <div
                          className={`w-full rounded-t-sm transition-all ${
                            bar.spike ? 'bg-brand-amber' : 'bg-brand-primary/80'
                          }`}
                          style={{ height: `${bar.mse}%` }}
                        />
                        <span className="text-[9px] font-mono text-brand-muted">{bar.frame}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
              {activeTab === 'acoustic' && (
                <div className="w-full space-y-2.5">
                  {[
                    { name: 'mfcc_delta_12', val: '+3.684', w: '85%', synthetic: true },
                    { name: 'mfcc_16', val: '+2.652', w: '65%', synthetic: true },
                    { name: 'f0_voicing_stability', val: '-1.410', w: '38%', synthetic: false },
                  ].map((item) => (
                    <div key={item.name} className="space-y-1">
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className="text-brand-text">{item.name}</span>
                        <span
                          className={`font-semibold ${
                            item.synthetic ? 'text-brand-amber-deep' : 'text-brand-primary'
                          }`}
                        >
                          {item.val}
                        </span>
                      </div>
                      <div className="h-1.5 w-full bg-brand-card2 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            item.synthetic ? 'bg-brand-amber' : 'bg-brand-primary'
                          }`}
                          style={{ width: item.w }}
                        />
                      </div>
                    </div>
                  ))}
                  <p className="text-[11px] text-brand-muted font-mono pt-1 text-center">
                    KernelSHAP Directional Impact (+ Synthetic / − Organic)
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Filterable & Sortable Ablation Matrix */}
      <AblationTable />

      {/* Dataset Split & Feature Provenance */}
      <div className="grid gap-5 md:grid-cols-2">
        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-4 shadow-xs">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5 text-brand-text">
              <Database className="h-5 w-5 text-brand-primary" />
              <h3 className="text-base font-display font-semibold">DeepFakeDetection (DFD) Split</h3>
            </div>
            <span className="font-mono text-xs font-semibold text-brand-primary">3,431 Clips</span>
          </div>

          <p className="text-xs text-brand-subtle leading-relaxed">
            Primary visual benchmark grouped strictly by source actor/sequence identity to prevent train/val/test data leakage.
          </p>

          {/* Proportional Split Bar */}
          <div className="space-y-2">
            <div className="h-3 w-full rounded-full overflow-hidden flex bg-brand-card2 p-0.5 gap-0.5">
              <div className="h-full rounded-l-full bg-brand-primary" style={{ width: '69.9%' }} title="Train: 2,398" />
              <div className="h-full bg-brand-amber" style={{ width: '15.1%' }} title="Validation: 519" />
              <div className="h-full rounded-r-full bg-brand-charcoal" style={{ width: '15.0%' }} title="Test: 514" />
            </div>
            <div className="grid grid-cols-3 gap-2 text-[11px] font-mono">
              <div className="flex items-center gap-1.5 text-brand-subtle">
                <span className="h-2 w-2 rounded-full bg-brand-primary shrink-0" />
                <span>Train: 2,398</span>
              </div>
              <div className="flex items-center gap-1.5 text-brand-subtle">
                <span className="h-2 w-2 rounded-full bg-brand-amber shrink-0" />
                <span>Val: 519</span>
              </div>
              <div className="flex items-center gap-1.5 text-brand-subtle">
                <span className="h-2 w-2 rounded-full bg-brand-charcoal shrink-0" />
                <span>Test: 514</span>
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between text-xs pt-2 border-t border-brand-border">
            <span className="text-brand-muted">30-Epoch Peak ROC-AUC</span>
            <span className="text-brand-primary font-mono font-semibold">95.03% (99.70% Precision)</span>
          </div>
        </div>

        <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-4 shadow-xs">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5 text-brand-text">
              <Sparkles className="h-5 w-5 text-brand-amber-deep" />
              <h3 className="text-base font-display font-semibold">LAV-DF Acoustic &amp; Cross-Modal</h3>
            </div>
            <span className="font-mono text-xs font-semibold text-brand-amber-deep">68 Descriptors</span>
          </div>

          <p className="text-xs text-brand-subtle leading-relaxed">
            Evaluated in <code className="font-mono text-brand-text">audio/audio-deepfake-detect</code> across 68 handcrafted acoustic descriptors paired with bidirectional cross-attention fusion.
          </p>

          <div className="grid grid-cols-3 gap-2 text-center">
            <div className="rounded-xl bg-brand-bg border border-brand-border p-2.5">
              <p className="text-xs font-mono font-bold text-brand-text">60</p>
              <p className="text-[10px] text-brand-muted">MFCC + Δ + Δ²</p>
            </div>
            <div className="rounded-xl bg-brand-bg border border-brand-border p-2.5">
              <p className="text-xs font-mono font-bold text-brand-text">F0 + Voicing</p>
              <p className="text-[10px] text-brand-muted">Pitch Dynamics</p>
            </div>
            <div className="rounded-xl bg-brand-bg border border-brand-border p-2.5">
              <p className="text-xs font-mono font-bold text-brand-text">6 Stats</p>
              <p className="text-[10px] text-brand-muted">Spectral / Energy</p>
            </div>
          </div>

          <div className="flex items-center justify-between text-xs pt-2 border-t border-brand-border">
            <span className="text-brand-muted">LAV-DF Audio / Fusion AUC</span>
            <span className="text-brand-amber-deep font-mono font-semibold">97.23% / 99.32%</span>
          </div>
        </div>
      </div>
    </div>
  )
}
