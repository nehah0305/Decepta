// What: This file implements the AblationTable module in frontend/src/components/analysis/AblationTable.tsx.
// How: Displays interactive filterable & sortable ROC-AUC benchmark validation comparisons with bar visualizations.
// Input: Validated Decepta ablation dataset metrics.
// Output: Interactive multi-branch benchmark comparison matrix.

import { useMemo, useState } from 'react'
import { ArrowUpDown, Award, Layers, ShieldCheck, Video, Volume2 } from 'lucide-react'

type ModalityFilter = 'All' | 'Visual' | 'Audio' | 'Spectral' | 'Multimodal'

interface AblationEntry {
  model: string
  modality: 'Visual' | 'Audio' | 'Spectral' | 'Multimodal'
  modalityTag: string
  rocNum: number
  precision?: string
  params: string
  dataset: string
  notes: string
  tier?: 'baseline' | 'visual_lead' | 'audio_lead' | 'fusion_sota'
  badge?: string
}

const ablationData: AblationEntry[] = [
  {
    model: 'Spatial CNN (Scratch)',
    modality: 'Visual',
    modalityTag: 'Visual',
    rocNum: 52.62,
    params: '4.1M',
    dataset: 'FF++',
    notes: 'Randomly initialized spatial baseline',
    tier: 'baseline',
  },
  {
    model: 'ResNet-50 (Frozen Backbone)',
    modality: 'Visual',
    modalityTag: 'Visual',
    rocNum: 56.82,
    params: '23.5M',
    dataset: 'FF++',
    notes: 'ImageNet features without deepfake fine-tuning',
    tier: 'baseline',
  },
  {
    model: 'FFT 2D Frequency CNN',
    modality: 'Spectral',
    modalityTag: 'Spectral',
    rocNum: 58.44,
    params: '1.8M',
    dataset: 'FF++',
    notes: '2D FFT log-magnitude high-frequency domain',
    tier: 'baseline',
  },
  {
    model: 'Spatial + FFT Concat Fusion',
    modality: 'Spectral',
    modalityTag: 'Visual+FFT',
    rocNum: 61.49,
    params: '5.9M',
    dataset: 'FF++',
    notes: 'Joint spatial + 2D spectral feature concatenation',
    tier: 'baseline',
  },
  {
    model: 'Spatial + Temporal Transformer',
    modality: 'Visual',
    modalityTag: 'Visual+Time',
    rocNum: 64.54,
    params: '12.4M',
    dataset: 'FF++',
    notes: 'Frame-to-frame temporal inconsistency attention',
    tier: 'baseline',
  },
  {
    model: 'ResNet-50 (Stage B, FF++ Baseline)',
    modality: 'Visual',
    modalityTag: 'Visual',
    rocNum: 72.88,
    params: '23.5M',
    dataset: 'FF++',
    notes: 'Cross-domain FF++ unblocked fine-tuning anchor',
    tier: 'baseline',
  },
  {
    model: 'ResNet-50 Stage B (30-Epoch DFD)',
    modality: 'Visual',
    modalityTag: 'Visual',
    rocNum: 95.03,
    precision: '99.70%',
    params: '23.5M',
    dataset: 'DFD (3,431)',
    notes: 'Production Visual Champion (94.23% F1, Epoch 18 anchor: 98.08% spec)',
    tier: 'visual_lead',
    badge: 'Visual Lead',
  },
  {
    model: 'Acoustic Transformer (68-Descriptor)',
    modality: 'Audio',
    modalityTag: 'Audio',
    rocNum: 97.23,
    precision: '97.25%',
    params: '286.4K',
    dataset: 'LAV-DF',
    notes: 'Production Audio Champion (91.42% Accuracy, MFCC+F0+KernelSHAP)',
    tier: 'audio_lead',
    badge: 'Audio Lead',
  },
  {
    model: 'Bidirectional Cross-Attention Fusion',
    modality: 'Multimodal',
    modalityTag: 'Multimodal',
    rocNum: 99.32,
    precision: '99.55%',
    params: '4.9M',
    dataset: 'LAV-DF',
    notes: 'Joint Audio-Visual SOTA (96.10% Accuracy across synced streams)',
    tier: 'fusion_sota',
    badge: 'Fusion SOTA',
  },
]

const filters: ModalityFilter[] = ['All', 'Visual', 'Audio', 'Spectral', 'Multimodal']

export const AblationTable = () => {
  const [filter, setFilter] = useState<ModalityFilter>('All')
  const [sortDesc, setSortDesc] = useState(true)

  const visibleRows = useMemo(() => {
    const filtered =
      filter === 'All' ? ablationData : ablationData.filter((row) => row.modality === filter)
    return [...filtered].sort((a, b) => (sortDesc ? b.rocNum - a.rocNum : a.rocNum - b.rocNum))
  }, [filter, sortDesc])

  const getBarClass = (tier?: AblationEntry['tier']) => {
    if (tier === 'fusion_sota') return 'bg-brand-charcoal'
    if (tier === 'audio_lead') return 'bg-brand-amber'
    if (tier === 'visual_lead') return 'bg-brand-primary'
    return 'bg-brand-muted/45'
  }

  const getBadgeClass = (tier?: AblationEntry['tier']) => {
    if (tier === 'fusion_sota') {
      return 'bg-brand-charcoal text-brand-amber border-brand-charcoal'
    }
    if (tier === 'audio_lead') {
      return 'bg-brand-amber-soft text-brand-amber-deep border-brand-amber-border'
    }
    return 'bg-brand-primary-soft text-brand-primary border-brand-border-glow'
  }

  return (
    <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-5 shadow-xs">
      <div className="flex items-start justify-between gap-4 flex-wrap">
        <div>
          <p className="text-[11px] font-semibold text-brand-muted uppercase tracking-wider mb-1">
            Experimental Benchmark Matrix
          </p>
          <h3 className="text-lg font-display font-bold text-brand-text">
            Multi-Branch Forensic Ablation Study
          </h3>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-primary-soft border border-brand-border-glow text-brand-primary text-xs font-medium">
            <Video className="h-3.5 w-3.5" />
            <span>Visual: 95.03%</span>
          </div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-amber-soft border border-brand-amber-border text-brand-amber-deep text-xs font-medium">
            <Volume2 className="h-3.5 w-3.5" />
            <span>Audio: 97.23%</span>
          </div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-charcoal border border-brand-charcoal text-white text-xs font-medium">
            <Award className="h-3.5 w-3.5 text-brand-amber" />
            <span>Fusion: 99.32%</span>
          </div>
        </div>
      </div>

      {/* Interactive Filter & Sort Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {filters.map((item) => (
            <button
              key={item}
              type="button"
              onClick={() => setFilter(item)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors border ${
                filter === item
                  ? 'bg-brand-primary text-white border-brand-primary shadow-xs'
                  : 'bg-brand-bg text-brand-subtle border-brand-border hover:text-brand-text hover:border-brand-border-glow'
              }`}
            >
              {item}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => setSortDesc((prev) => !prev)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-brand-border bg-brand-bg px-3 py-1.5 text-xs font-medium text-brand-subtle hover:text-brand-text hover:border-brand-border-glow transition-colors"
        >
          <ArrowUpDown className="h-3.5 w-3.5 text-brand-primary" />
          <span>{sortDesc ? 'Highest AUC First' : 'Baseline Progression'}</span>
        </button>
      </div>

      <div className="overflow-x-auto rounded-xl border border-brand-border bg-brand-card">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-brand-border bg-brand-bg text-[11px] uppercase tracking-wider text-brand-muted">
            <tr>
              <th className="py-3 px-4 font-semibold">Model Architecture</th>
              <th className="py-3 px-3 font-semibold text-center">Modality</th>
              <th className="py-3 px-4 font-semibold">Validation ROC-AUC</th>
              <th className="py-3 px-3 font-semibold text-center">Params / Precision</th>
              <th className="py-3 px-4 font-semibold">Findings &amp; Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-brand-border text-brand-text">
            {visibleRows.map((row) => {
              const isChamp = row.tier !== 'baseline'
              return (
                <tr
                  key={row.model}
                  className={
                    isChamp
                      ? 'bg-brand-bg/70 font-medium'
                      : 'hover:bg-brand-bg/45 transition-colors'
                  }
                >
                  <td className="py-3.5 px-4 text-xs sm:text-sm text-brand-text">
                    <div className="font-semibold">{row.model}</div>
                    <div className="text-[11px] font-mono text-brand-muted mt-0.5">{row.dataset}</div>
                  </td>
                  <td className="py-3.5 px-3 text-center">
                    <span className="inline-block rounded-md border border-brand-border bg-brand-bg px-2 py-0.5 text-[11px] font-mono text-brand-subtle">
                      {row.modalityTag}
                    </span>
                  </td>
                  <td className="py-3.5 px-4 min-w-[190px]">
                    <div className="flex items-center justify-between gap-2 mb-1.5">
                      <span
                        className={`font-mono font-bold text-sm ${
                          row.tier === 'audio_lead'
                            ? 'text-brand-amber-deep'
                            : row.tier === 'visual_lead'
                            ? 'text-brand-primary'
                            : row.tier === 'fusion_sota'
                            ? 'text-brand-charcoal'
                            : 'text-brand-subtle'
                        }`}
                      >
                        {row.rocNum.toFixed(2)}%
                      </span>
                    </div>
                    <div className="h-2 w-full rounded-full bg-brand-card2 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${getBarClass(row.tier)}`}
                        style={{ width: `${Math.min(row.rocNum, 100)}%` }}
                      />
                    </div>
                  </td>
                  <td className="py-3.5 px-3 text-center font-mono text-xs text-brand-subtle">
                    <div>{row.params}</div>
                    {row.precision ? (
                      <div className="text-[10px] text-brand-primary font-semibold mt-0.5">
                        {row.precision} prec
                      </div>
                    ) : null}
                  </td>
                  <td className="py-3.5 px-4 text-xs text-brand-subtle">
                    <div className="flex items-center gap-2 flex-wrap">
                      {row.badge && (
                        <span
                          className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold shrink-0 ${getBadgeClass(row.tier)}`}
                        >
                          {row.badge}
                        </span>
                      )}
                      <span>{row.notes}</span>
                    </div>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        <div className="rounded-xl bg-brand-bg p-4 border border-brand-border space-y-1.5">
          <div className="flex items-center gap-2 text-brand-text text-xs font-semibold uppercase tracking-wider">
            <Layers className="h-3.5 w-3.5 text-brand-primary" />
            <span>Multi-Domain Architecture</span>
          </div>
          <p className="text-xs leading-relaxed text-brand-subtle">
            Pairs a fine-tuned ResNet-50 spatial visual backbone (95.03% ROC-AUC on DFD) with a 68-descriptor Acoustic Transformer (97.23% ROC-AUC on LAV-DF) for cross-modal verification.
          </p>
        </div>

        <div className="rounded-xl bg-brand-bg p-4 border border-brand-border space-y-1.5">
          <div className="flex items-center gap-2 text-brand-text text-xs font-semibold uppercase tracking-wider">
            <ShieldCheck className="h-3.5 w-3.5 text-brand-amber-deep" />
            <span>Explainable Attribution</span>
          </div>
          <p className="text-xs leading-relaxed text-brand-subtle">
            Integrates <code className="font-mono text-brand-text">audio/audio-deepfake-detect</code> (286,410 parameters) with KernelSHAP per-feature attribution and frame-level visual quantile scoring.
          </p>
        </div>
      </div>
    </div>
  )
}
