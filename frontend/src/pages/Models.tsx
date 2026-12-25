// What: This file implements the Models module in frontend/src/pages/Models.tsx.
// How: Presents trained model specs, interactive domain representation explorer, ablation matrix, and dataset details.
// Input: Selected feature tab state.
// Output: Model explorer and research benchmarks view on light clinical surfaces.

import { useState } from 'react'
import { Activity, Database, Video, Volume2 } from 'lucide-react'
import { AblationTable } from '../components/analysis/AblationTable'
import { Badge } from '../components/ui/Badge'

export const Models = () => {
  const [activeTab, setActiveTab] = useState<'spatial' | 'fft' | 'temporal' | 'acoustic'>('spatial')

  return (
    <div className="space-y-6 animate-fade-in">
      <header className="space-y-1.5">
        <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
          Research &amp; Multi-Branch Benchmarks
        </p>
        <h1 className="text-2xl sm:text-3xl font-display font-bold text-slate-900">
          Model Architecture Explorer
        </h1>
        <p className="text-sm text-slate-600">
          Inspect active model architectures, ablation benchmarks, dataset coverage, and domain signals.
        </p>
      </header>

      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-5 flex flex-col justify-between shadow-xs">
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-indigo-50 border border-indigo-200 text-indigo-700 text-xs font-medium">
                <Video className="h-3.5 w-3.5" /> Visual Branch
              </span>
              <span className="text-xs font-mono text-slate-500">DFD 30 Epochs</span>
            </div>
            <h2 className="text-xl font-display font-bold text-slate-900">
              ResNet-50 Stage B (Dual-Checkpoint)
            </h2>
            <p className="text-slate-600 text-xs leading-relaxed">
              Combines a high-specificity Epoch 18 anchor (98.08% validation specificity) with an Epoch 21 latent face-swap detector and inter-frame MSE verification across MTCNN-aligned crops.
            </p>
          </div>

          <div className="grid grid-cols-4 gap-2 text-center">
            <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-200">
              <p className="text-[10px] uppercase font-medium text-slate-500">ROC-AUC</p>
              <p className="text-base font-mono font-bold text-indigo-600">95.03%</p>
            </div>
            <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-200">
              <p className="text-[10px] uppercase font-medium text-slate-500">Precision</p>
              <p className="text-base font-mono font-bold text-slate-900">99.7%</p>
            </div>
            <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-200">
              <p className="text-[10px] uppercase font-medium text-slate-500">F1-Score</p>
              <p className="text-base font-mono font-bold text-slate-900">94.2%</p>
            </div>
            <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-200">
              <p className="text-[10px] uppercase font-medium text-slate-500">Params</p>
              <p className="text-base font-mono font-bold text-slate-900">23.5M</p>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-5 flex flex-col justify-between shadow-xs">
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-indigo-50 border border-indigo-200 text-indigo-700 text-xs font-medium">
                <Volume2 className="h-3.5 w-3.5" /> Audio Branch
              </span>
              <span className="text-xs font-mono text-slate-500">LAV-DF Test Split</span>
            </div>
            <h2 className="text-xl font-display font-bold text-slate-900">
              Acoustic Transformer (Audio)
            </h2>
            <p className="text-slate-600 text-xs leading-relaxed">
              2-layer Transformer encoder with attention pooling over 68 acoustic descriptors (20 MFCCs, deltas, double-deltas, F0 pitch, spectral rolloff, ZCR, and energy) with KernelSHAP attribution.
            </p>
          </div>

          <div className="grid grid-cols-4 gap-2 text-center">
            <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-200">
              <p className="text-[10px] uppercase font-medium text-slate-500">ROC-AUC</p>
              <p className="text-base font-mono font-bold text-indigo-600">97.23%</p>
            </div>
            <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-200">
              <p className="text-[10px] uppercase font-medium text-slate-500">Precision</p>
              <p className="text-base font-mono font-bold text-slate-900">97.2%</p>
            </div>
            <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-200">
              <p className="text-[10px] uppercase font-medium text-slate-500">Accuracy</p>
              <p className="text-base font-mono font-bold text-slate-900">91.4%</p>
            </div>
            <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-200">
              <p className="text-[10px] uppercase font-medium text-slate-500">Params</p>
              <p className="text-base font-mono font-bold text-slate-900">286K</p>
            </div>
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-5 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-200 pb-4">
          <div>
            <h3 className="text-lg font-display font-bold text-slate-900">Feature Representation Explorer</h3>
            <p className="text-xs text-slate-600">Inspect how each forensic domain isolates manipulation signals.</p>
          </div>

          <div className="inline-flex items-center gap-1 bg-slate-100 p-1 rounded-xl border border-slate-200 flex-wrap">
            {(
              [
                ['spatial', 'Spatial RGB'],
                ['fft', '2D FFT Spectrum'],
                ['temporal', 'Temporal Motion'],
                ['acoustic', 'Acoustic SHAP'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  activeTab === id
                    ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                    : 'text-slate-600 hover:text-slate-900 border border-transparent'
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
            <h4 className="text-lg font-display font-semibold text-slate-900">
              {activeTab === 'spatial' && 'Edge & Facial Contour Gradient Inspection'}
              {activeTab === 'fft' && 'High-Frequency Neural Upsampling Artifacts'}
              {activeTab === 'temporal' && 'Temporal Frame-to-Frame Morphing & Jitter'}
              {activeTab === 'acoustic' && '68-Descriptor Cepstral & Formant Attribution'}
            </h4>
            <p className="text-sm text-slate-600 leading-relaxed">
              {activeTab === 'spatial' &&
                'Isolates localized spatial discontinuities where face-swapping generators blend synthetic facial textures with original neck and hairline regions.'}
              {activeTab === 'fft' &&
                'Inspects 2D Fast Fourier Transform log-magnitude spectra for periodic upsampling grid patterns absent in natural camera optics.'}
              {activeTab === 'temporal' &&
                'Measures consecutive aligned-face MSE and Laplacian sharpness across frames to distinguish true morphing warps from ordinary camera shake.'}
              {activeTab === 'acoustic' &&
                'Computes KernelSHAP attributions over 20 MFCCs, velocity/acceleration deltas, F0 pitch contour, and spectral rolloff to highlight vocoder synthesis.'}
            </p>

            <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-200 flex items-center justify-between text-xs">
              <span className="text-slate-600 font-medium">Validated Benchmark ROC-AUC</span>
              <span className="text-indigo-600 font-mono font-semibold">
                {activeTab === 'acoustic' ? '0.9723 (LAV-DF)' : '0.9503 (DFD)'}
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-5">
            <div className="h-56 rounded-lg bg-white border border-slate-200 flex flex-col items-center justify-center p-4 space-y-3">
              {activeTab === 'spatial' && (
                <>
                  <div className="h-24 w-24 rounded-full border-2 border-dashed border-rose-400 bg-rose-50 flex items-center justify-center text-rose-700 font-mono text-[11px] font-medium text-center px-2">
                    Jawline / Seam Region
                  </div>
                  <p className="text-xs text-slate-600 font-mono">Canonical 224×224 Aligned Crop</p>
                </>
              )}
              {activeTab === 'fft' && (
                <>
                  <div className="grid grid-cols-4 gap-2 p-3 rounded-lg bg-slate-50 border border-slate-200">
                    {Array.from({ length: 8 }).map((_, i) => (
                      <div key={i} className="h-7 w-7 rounded bg-indigo-100 border border-indigo-200" />
                    ))}
                  </div>
                  <p className="text-xs text-slate-600 font-mono">2D FFT High-Frequency Sub-bands</p>
                </>
              )}
              {activeTab === 'temporal' && (
                <>
                  <Activity className="h-12 w-12 text-indigo-600" />
                  <p className="text-xs text-slate-600 font-mono">Inter-Frame MSE &amp; Sharpness Gate</p>
                </>
              )}
              {activeTab === 'acoustic' && (
                <div className="w-full space-y-2.5">
                  {[
                    ['mfcc_delta_12', '+3.684', '85%'],
                    ['mfcc_16', '+2.652', '65%'],
                    ['spectral_rolloff', '+1.645', '45%'],
                  ].map(([name, val, w]) => (
                    <div key={name} className="space-y-1">
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className="text-slate-900">{name}</span>
                        <span className="text-rose-600 font-semibold">{val}</span>
                      </div>
                      <div className="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
                        <div className="h-full bg-rose-500 rounded-full" style={{ width: w }} />
                      </div>
                    </div>
                  ))}
                  <p className="text-[11px] text-slate-500 font-mono pt-1 text-center">
                    KernelSHAP Feature Impact
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      <AblationTable />

      <div className="grid gap-5 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-3 shadow-xs">
          <div className="flex items-center gap-2.5 text-slate-900">
            <Database className="h-5 w-5 text-indigo-600" />
            <h3 className="text-base font-display font-semibold">DeepFakeDetection (DFD)</h3>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Primary visual benchmark dataset containing 3,431 video sequences (2,398 train, 519 validation, 514 test) grouped by source identity to prevent split leakage.
          </p>
          <div className="flex items-center justify-between text-xs pt-2 border-t border-slate-200">
            <span className="text-slate-500">Visual Benchmark</span>
            <span className="text-indigo-600 font-mono font-semibold">95.03% ROC-AUC</span>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-3 shadow-xs">
          <div className="flex items-center gap-2.5 text-slate-900">
            <Volume2 className="h-5 w-5 text-indigo-600" />
            <h3 className="text-base font-display font-semibold">LAV-DF Audio Split</h3>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Primary benchmark for the Acoustic Transformer in <code className="font-mono text-slate-800">audio/audio-deepfake-detect</code>, evaluating 68 descriptors and KernelSHAP feature attributions.
          </p>
          <div className="flex items-center justify-between text-xs pt-2 border-t border-slate-200">
            <span className="text-slate-500">Acoustic Benchmark</span>
            <span className="text-indigo-600 font-mono font-semibold">97.23% ROC-AUC</span>
          </div>
        </div>
      </div>
    </div>
  )
}
