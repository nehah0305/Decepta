// What: This file implements the Tabs module in frontend/src/components/ui/Tabs.tsx.
// How: Renders a crisp segmented control on light clinical surfaces.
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
  <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-1">
    {items.map((item) => (
      <button
        key={item.value}
        type="button"
        onClick={() => onChange(item.value)}
        className={`rounded-lg px-4 py-1.5 text-sm font-medium transition-colors ${
          value === item.value
            ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
            : 'text-slate-600 hover:text-slate-900 border border-transparent'
        }`}
      >
        {item.label}
      </button>
    ))}
  </div>
)
