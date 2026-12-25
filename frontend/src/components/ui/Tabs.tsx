// What: This file implements the Tabs module in frontend/src/components/ui/Tabs.tsx.
// How: Provides a restrained segmented control with subtle active surface contrast.
// Input: Selected value, item definitions, and onChange handler.
// Output: Segmented tab selector.

interface TabItem<T extends string> {
  label: string
  value: T
}

interface TabsProps<T extends string> {
  value: T
  items: TabItem<T>[]
  onChange: (value: T) => void
}

export const Tabs = <T extends string>({ value, items, onChange }: TabsProps<T>) => (
  <div className="inline-flex rounded-xl border border-brand-border bg-brand-surface p-1">
    {items.map((item) => (
      <button
        key={item.value}
        type="button"
        onClick={() => onChange(item.value)}
        className={`rounded-lg px-4 py-1.5 text-sm font-medium transition-colors ${
          value === item.value
            ? 'bg-brand-card2 text-brand-text shadow-xs border border-white/10'
            : 'text-brand-subtle hover:text-brand-text border border-transparent'
        }`}
      >
        {item.label}
      </button>
    ))}
  </div>
)
