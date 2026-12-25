// What: This file implements the DetectionTimeline module in frontend/src/components/analysis/DetectionTimeline.tsx.
// How: Displays pipeline processing stages in a clean horizontal progress bar and compact grid.
// Input: Array of TimelineEvent entries.
// Output: Visual pipeline stage timeline.

import type { TimelineEvent } from '../../types'

interface DetectionTimelineProps {
  events: TimelineEvent[]
}

export const DetectionTimeline = ({ events }: DetectionTimelineProps) => (
  <div className="space-y-3.5">
    <div className="h-2.5 overflow-hidden rounded-full bg-brand-bg border border-brand-border flex items-center p-0.5 gap-0.5">
      {events.map((event) => (
        <div
          key={event.label}
          className={`h-full rounded-full transition-all duration-500 ${
            event.active ? 'bg-teal-500' : 'bg-brand-card2'
          }`}
          style={{ width: `${event.end - event.start}%` }}
          title={`${event.label}: ${event.start}% – ${event.end}%`}
        />
      ))}
    </div>

    <div className="grid gap-2.5 sm:grid-cols-2 md:grid-cols-4">
      {events.map((event) => (
        <div
          key={event.label}
          className={`rounded-xl border p-3 space-y-1 ${
            event.active
              ? 'border-brand-border bg-brand-surface text-brand-text'
              : 'border-brand-border/50 bg-brand-card/40 text-brand-muted'
          }`}
        >
          <div className="flex items-center justify-between gap-2 text-xs font-medium">
            <span className="truncate">{event.label}</span>
            <span className="font-mono text-[10px] text-brand-bright shrink-0">
              {event.end - event.start}%
            </span>
          </div>
          <p className="text-[11px] font-mono text-brand-muted">
            Stage {event.start}–{event.end}%
          </p>
        </div>
      ))}
    </div>
  </div>
)
