// What: This file implements the Progress module in frontend/src/components/ui/Progress.tsx.
// How: Renders a crisp progress track and indigo fill bar.
// Input: Percentage value 0-100.
// Output: Progress indicator bar.

interface ProgressProps {
  value: number
}

export const Progress = ({ value }: ProgressProps) => (
  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
    <div
      className="h-full rounded-full bg-indigo-600 transition-all duration-300"
      style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
    />
  </div>
)
