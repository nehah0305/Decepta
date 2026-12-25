// What: This file implements the Toggle module in frontend/src/components/ui/Toggle.tsx.
// How: Renders an accessible switch control for light workspace panels.
// Input: label, checked boolean, and onChange handler.
// Output: Labeled toggle switch.

interface ToggleProps {
  label: string
  checked: boolean
  onChange: (checked: boolean) => void
}

export const Toggle = ({ label, checked, onChange }: ToggleProps) => (
  <label className="flex items-center justify-between gap-4 rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 cursor-pointer">
    <span className="text-sm text-brand-subtle">{label}</span>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`relative h-6 w-11 rounded-full border transition-colors ${
        checked ? 'border-brand-primary bg-brand-primary' : 'border-brand-border bg-brand-card2'
      }`}
    >
      <span
        className={`absolute top-0.5 h-[18px] w-[18px] rounded-full bg-white shadow-xs transition-all ${
          checked ? 'left-5' : 'left-0.5'
        }`}
      />
    </button>
  </label>
)
