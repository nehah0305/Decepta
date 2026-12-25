// What: This file implements the AblationTable module in frontend/src/components/analysis/AblationTable.tsx.
// How: Displays benchmark validation ROC-AUC comparisons across visual, acoustic, and fusion models.
// Input: Static validated benchmark dataset metrics.
// Output: Clean editorial benchmark table without heavy visual clutter.

import { Award, Layers, ShieldCheck, Volume2, Video } from 'lucide-react'

export const AblationTable = () => {
  const ablationData = [
    {
      model: 'Spatial CNN (Scratch)',
      modality: 'Visual',
      roc: '52.62%',
      notes: 'Baseline spatial architecture',
    },
    {
      model: 'ResNet-50 (Frozen Backbone)',
      modality: 'Visual',
      roc: '56.82%',
      notes: 'Feature extraction only',
    },
    {
      model: 'FFT 2D Frequency CNN',
      modality: 'Spectral',
      roc: '58.44%',
      notes: '2D FFT Log-Magnitude domain',
    },
    {
      model: 'Spatial + FFT Concat Fusion',
      modality: 'Visual+FFT',
      roc: '61.49%',
      notes: 'Spatial + 2D FFT concatenation',
    },
    {
      model: 'Spatial + Temporal Transformer',
      modality: 'Visual+Time',
      roc: '64.54%',
      notes: 'Sequence-level modeling',
    },
    {
      model: 'ResNet-50 (Stage B, FF++ Baseline)',
      modality: 'Visual',
      roc: '72.88%',
      notes: 'Initial visual baseline on FF++',
    },
    {
      model: 'ResNet-50 Stage B (Full 30-Epoch DFD)',
      modality: 'Visual',
      roc: '95.03%',
      notes: 'Visual Branch Champion (99.70% Precision, 94.23% F1 on 3,431 DFD clips)',
      highlight: true,
      badge: 'Visual Lead',
    },
    {
      model: 'Acoustic Transformer (LAV-DF Audio Branch)',
      modality: 'Audio',
      roc: '97.23%',
      notes: 'Audio Branch Champion (68 Descriptors, 97.25% Precision, 286K params)',
      highlight: true,
      badge: 'Audio Lead',
    },
    {
      model: 'Bidirectional Cross-Attention Fusion (LAV-DF)',
      modality: 'Multimodal',
      roc: '99.32%',
      notes: 'Joint Audio-Visual Fusion (99.55% Precision, 4.9M params)',
      highlight: true,
      badge: 'Fusion SOTA',
    },
  ]

  return (
    <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5">
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <div>
          <p className="text-[11px] font-semibold text-brand-muted uppercase tracking-wider mb-1">
            Experimental Benchmark Matrix
          </p>
          <h3 className="text-lg font-display font-bold text-brand-text">
            Multi-Branch Forensic Ablation Study
          </h3>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-surface border border-brand-border text-brand-subtle text-xs font-medium">
            <Video className="h-3.5 w-3.5 text-brand-bright" />
            <span>Visual: 95.03%</span>
          </div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-surface border border-brand-border text-brand-subtle text-xs font-medium">
            <Volume2 className="h-3.5 w-3.5 text-brand-bright" />
            <span>Audio: 97.23%</span>
          </div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-surface border border-brand-border text-brand-subtle text-xs font-medium">
            <Award className="h-3.5 w-3.5 text-brand-bright" />
            <span>Fusion: 99.32%</span>
          </div>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-brand-border bg-brand-surface/70">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-brand-border bg-brand-surface text-[11px] uppercase tracking-wider text-brand-muted">
            <tr>
              <th className="py-3 px-4 font-semibold">Model Architecture</th>
              <th className="py-3 px-3 font-semibold text-center">Modality</th>
              <th className="py-3 px-4 font-semibold text-center">Validation ROC-AUC</th>
              <th className="py-3 px-4 font-semibold">Findings &amp; Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-brand-border text-brand-text">
            {ablationData.map((row, idx) => (
              <tr
                key={idx}
                className={
                  row.highlight
                    ? 'bg-teal-500/[0.06] font-medium'
                    : 'hover:bg-white/[0.02] transition-colors'
                }
              >
                <td className="py-3 px-4 text-xs sm:text-sm text-brand-text">{row.model}</td>
                <td className="py-3 px-3 text-center text-xs font-mono text-brand-subtle">
                  {row.modality}
                </td>
                <td
                  className={`py-3 px-4 text-center font-mono font-semibold text-sm ${
                    row.highlight ? 'text-brand-bright' : 'text-brand-text'
                  }`}
                >
                  {row.roc}
                </td>
                <td className="py-3 px-4 text-xs text-brand-subtle">
                  <div className="flex items-center gap-2 flex-wrap">
                    {row.badge && (
                      <span className="px-2 py-0.5 rounded-full bg-teal-500/15 border border-teal-500/25 text-brand-bright text-[10px] font-semibold shrink-0">
                        {row.badge}
                      </span>
                    )}
                    <span>{row.notes}</span>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        <div className="rounded-xl bg-brand-surface/70 p-4 border border-brand-border space-y-1.5">
          <div className="flex items-center gap-2 text-brand-text text-xs font-semibold uppercase tracking-wider">
            <Layers className="h-3.5 w-3.5 text-brand-bright" />
            <span>Multi-Domain Architecture</span>
          </div>
          <p className="text-xs leading-relaxed text-brand-subtle">
            Pairs a fine-tuned ResNet-50 spatial visual backbone (95.03% ROC-AUC on DFD) with a 68-descriptor Acoustic Transformer (97.23% ROC-AUC on LAV-DF) for cross-modal verification.
          </p>
        </div>

        <div className="rounded-xl bg-brand-surface/70 p-4 border border-brand-border space-y-1.5">
          <div className="flex items-center gap-2 text-brand-text text-xs font-semibold uppercase tracking-wider">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
            <span>Explainable Attribution</span>
          </div>
          <p className="text-xs leading-relaxed text-brand-subtle">
            Integrates <code className="text-brand-text font-mono">audio/audio-deepfake-detect</code> (286,410 parameters) with KernelSHAP per-feature attribution and frame-level visual quantile scoring.
          </p>
        </div>
      </div>
    </div>
  )
}
