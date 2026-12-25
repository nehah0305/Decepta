// What: This file implements the AblationTable module in frontend/src/components/analysis/AblationTable.tsx.
// How: Displays benchmark validation ROC-AUC comparisons on a crisp light clinical table.
// Input: Static validated benchmark dataset metrics.
// Output: Editorial benchmark table.

import { Award, Layers, ShieldCheck, Video, Volume2 } from 'lucide-react'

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
    <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-5 shadow-xs">
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <div>
          <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider mb-1">
            Experimental Benchmark Matrix
          </p>
          <h3 className="text-lg font-display font-bold text-slate-900">
            Multi-Branch Forensic Ablation Study
          </h3>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-50 border border-slate-200 text-slate-700 text-xs font-medium">
            <Video className="h-3.5 w-3.5 text-indigo-600" />
            <span>Visual: 95.03%</span>
          </div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-50 border border-slate-200 text-slate-700 text-xs font-medium">
            <Volume2 className="h-3.5 w-3.5 text-indigo-600" />
            <span>Audio: 97.23%</span>
          </div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-50 border border-slate-200 text-slate-700 text-xs font-medium">
            <Award className="h-3.5 w-3.5 text-indigo-600" />
            <span>Fusion: 99.32%</span>
          </div>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
            <tr>
              <th className="py-3 px-4 font-semibold">Model Architecture</th>
              <th className="py-3 px-3 font-semibold text-center">Modality</th>
              <th className="py-3 px-4 font-semibold text-center">Validation ROC-AUC</th>
              <th className="py-3 px-4 font-semibold">Findings &amp; Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 text-slate-900">
            {ablationData.map((row, idx) => (
              <tr
                key={idx}
                className={
                  row.highlight
                    ? 'bg-indigo-50/50 font-medium'
                    : 'hover:bg-slate-50/80 transition-colors'
                }
              >
                <td className="py-3 px-4 text-xs sm:text-sm text-slate-900">{row.model}</td>
                <td className="py-3 px-3 text-center text-xs font-mono text-slate-600">
                  {row.modality}
                </td>
                <td
                  className={`py-3 px-4 text-center font-mono font-semibold text-sm ${
                    row.highlight ? 'text-indigo-700' : 'text-slate-800'
                  }`}
                >
                  {row.roc}
                </td>
                <td className="py-3 px-4 text-xs text-slate-600">
                  <div className="flex items-center gap-2 flex-wrap">
                    {row.badge && (
                      <span className="px-2 py-0.5 rounded-full bg-indigo-100 border border-indigo-200 text-indigo-700 text-[10px] font-semibold shrink-0">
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
        <div className="rounded-xl bg-slate-50 p-4 border border-slate-200 space-y-1.5">
          <div className="flex items-center gap-2 text-slate-900 text-xs font-semibold uppercase tracking-wider">
            <Layers className="h-3.5 w-3.5 text-indigo-600" />
            <span>Multi-Domain Architecture</span>
          </div>
          <p className="text-xs leading-relaxed text-slate-600">
            Pairs a fine-tuned ResNet-50 spatial visual backbone (95.03% ROC-AUC on DFD) with a 68-descriptor Acoustic Transformer (97.23% ROC-AUC on LAV-DF) for cross-modal verification.
          </p>
        </div>

        <div className="rounded-xl bg-slate-50 p-4 border border-slate-200 space-y-1.5">
          <div className="flex items-center gap-2 text-slate-900 text-xs font-semibold uppercase tracking-wider">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
            <span>Explainable Attribution</span>
          </div>
          <p className="text-xs leading-relaxed text-slate-600">
            Integrates <code className="font-mono text-slate-800">audio/audio-deepfake-detect</code> (286,410 parameters) with KernelSHAP per-feature attribution and frame-level visual quantile scoring.
          </p>
        </div>
      </div>
    </div>
  )
}
