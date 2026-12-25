// What: This file implements the Landing module in frontend/src/pages/Landing.tsx.
// How: Presents a clean, high-contrast editorial introduction to Decepta without overpowering visual clutter.
// Input: None.
// Output: Marketing & architecture overview landing page.

import { Activity, ArrowRight, Cpu, FileText, Layers, Lock, ShieldCheck } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Button } from '../components/ui/Button'

export const Landing = () => (
  <div className="relative min-h-screen bg-brand-bg text-brand-text">
    <div className="pointer-events-none absolute inset-0 bg-grid-overlay opacity-40" />

    <div className="relative z-10 mx-auto max-w-6xl px-6 pt-10 pb-24 space-y-20">
      {/* Top Navigation */}
      <header className="flex items-center justify-between border-b border-brand-border pb-5">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-teal-500/30 bg-teal-500/15 text-brand-bright">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <h2 className="font-display text-lg font-bold tracking-tight text-brand-text">Decepta</h2>
            <p className="text-[11px] font-medium text-brand-muted">Multimodal Deepfake Forensics</p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <Link to="/login">
            <Button variant="ghost" className="px-4 py-2 text-sm">
              Sign In
            </Button>
          </Link>
          <Link to="/detect">
            <Button className="px-4 py-2 text-sm">
              Launch Analyzer <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        </div>
      </header>

      {/* Hero Section */}
      <section className="text-center space-y-6 max-w-3xl mx-auto pt-4">
        <div className="inline-flex items-center gap-2 rounded-full border border-brand-border bg-brand-card px-3.5 py-1.5 text-xs font-medium text-brand-subtle animate-fade-in">
          <span className="h-1.5 w-1.5 rounded-full bg-brand-bright" />
          <span>ResNet-50 Stage B (95.03% AUC) • Acoustic Transformer (97.23% AUC)</span>
        </div>

        <div className="space-y-4 animate-fade-in">
          <h1 className="font-display text-4xl sm:text-5xl lg:text-6xl font-bold leading-[1.1] tracking-tight text-brand-text">
            Forensic Audio &amp; Video Authenticity Verification
          </h1>
          <p className="text-base sm:text-lg text-brand-subtle max-w-2xl mx-auto leading-relaxed">
            Inspect facial boundary artifacts, temporal frame stability, and 68-descriptor vocal acoustics through a unified, explainable multimodal pipeline.
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-center gap-3 pt-2 animate-fade-in">
          <Link to="/detect">
            <Button leftIcon={<Cpu className="h-4 w-4" />} className="px-6 py-3 text-sm font-semibold">
              Start Forensic Scan
            </Button>
          </Link>
          <Link to="/models">
            <Button variant="secondary" leftIcon={<FileText className="h-4 w-4" />} className="px-6 py-3 text-sm font-semibold">
              View Benchmarks
            </Button>
          </Link>
        </div>
      </section>

      {/* Key Metrics */}
      <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="rounded-2xl border border-brand-border bg-brand-card p-5 space-y-1">
          <p className="text-2xl font-display font-bold text-brand-text">95.03%</p>
          <p className="text-xs font-medium text-brand-muted">Visual Validation ROC-AUC</p>
        </div>
        <div className="rounded-2xl border border-brand-border bg-brand-card p-5 space-y-1">
          <p className="text-2xl font-display font-bold text-brand-text">97.23%</p>
          <p className="text-xs font-medium text-brand-muted">Acoustic Validation ROC-AUC</p>
        </div>
        <div className="rounded-2xl border border-brand-border bg-brand-card p-5 space-y-1">
          <p className="text-2xl font-display font-bold text-brand-text">3,431 Clips</p>
          <p className="text-xs font-medium text-brand-muted">DFD Audited Dataset</p>
        </div>
        <div className="rounded-2xl border border-brand-border bg-brand-card p-5 space-y-1">
          <p className="text-2xl font-display font-bold text-brand-text">99.7%</p>
          <p className="text-xs font-medium text-brand-muted">Visual Precision</p>
        </div>
      </section>

      {/* Pillars */}
      <section className="space-y-8">
        <div className="text-center space-y-2">
          <h2 className="font-display text-2xl font-bold text-brand-text">Multimodal Forensic Architecture</h2>
          <p className="text-sm text-brand-subtle max-w-xl mx-auto">
            Combines spatial neural inspection, acoustic cepstral analysis, and auditable report generation.
          </p>
        </div>

        <div className="grid gap-5 md:grid-cols-3">
          <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-3">
            <div className="p-2.5 rounded-xl bg-brand-surface border border-brand-border text-brand-bright w-fit">
              <Layers className="h-5 w-5" />
            </div>
            <h3 className="font-display text-base font-semibold text-brand-text">Dual-Checkpoint Visual Audit</h3>
            <p className="text-sm text-brand-subtle leading-relaxed">
              Pairs a high-specificity ResNet-50 anchor with a latent diffusion detector and temporal MSE tracking to catch face swaps without false-flagging camera shake.
            </p>
          </div>

          <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-3">
            <div className="p-2.5 rounded-xl bg-brand-surface border border-brand-border text-brand-bright w-fit">
              <Activity className="h-5 w-5" />
            </div>
            <h3 className="font-display text-base font-semibold text-brand-text">Acoustic Transformer &amp; SHAP</h3>
            <p className="text-sm text-brand-subtle leading-relaxed">
              Evaluates 68 acoustic descriptors across 16 kHz audio streams with KernelSHAP attributions explaining synthetic vocoder signatures.
            </p>
          </div>

          <div className="rounded-2xl border border-brand-border bg-brand-card p-6 space-y-3">
            <div className="p-2.5 rounded-xl bg-brand-surface border border-brand-border text-brand-bright w-fit">
              <Lock className="h-5 w-5" />
            </div>
            <h3 className="font-display text-base font-semibold text-brand-text">Traceable Audit Reports</h3>
            <p className="text-sm text-brand-subtle leading-relaxed">
              Generates printable forensic audit reports documenting file-specific probabilities, frame telemetry, and localized findings.
            </p>
          </div>
        </div>
      </section>
    </div>
  </div>
)
