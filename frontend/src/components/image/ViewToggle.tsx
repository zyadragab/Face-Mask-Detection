import { cx } from '@/lib/cx';

export type ImageView = 'annotated' | 'original';

const OPTIONS: ReadonlyArray<{ value: ImageView; label: string }> = [
  { value: 'annotated', label: 'Annotated' },
  { value: 'original', label: 'Original' },
];

export function ViewToggle({ value, onChange }: { value: ImageView; onChange: (view: ImageView) => void }) {
  return (
    <div role="group" aria-label="Image view" className="inline-flex rounded-lg border border-line-strong bg-ink-900 p-0.5">
      {OPTIONS.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-pressed={value === option.value}
          onClick={() => onChange(option.value)}
          className={cx(
            'rounded-md px-3 py-1 text-xs font-medium transition-colors',
            value === option.value ? 'bg-ink-600 text-fg' : 'text-fg-muted hover:text-fg',
          )}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
