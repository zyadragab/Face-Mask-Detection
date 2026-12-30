import { CheckCircle2, ScanFace, ShieldAlert, XCircle, type LucideIcon } from 'lucide-react';
import { CLASS_STYLES } from '@/lib/classStyle';
import { formatInteger } from '@/lib/format';
import type { Statistics } from '@/types/api';

interface StatCardsProps {
  /** Statistics of ONE image or frame. null shows dashes (nothing to report yet). */
  statistics: Statistics | null;
  caption?: string;
}

interface CardSpec {
  key: keyof Statistics;
  label: string;
  color: string;
  icon: LucideIcon;
}

const CARDS: readonly CardSpec[] = [
  { key: 'total_faces', label: 'Total Faces', color: '#22D3EE', icon: ScanFace },
  { key: 'with_mask', label: CLASS_STYLES.with_mask.statLabel, color: CLASS_STYLES.with_mask.color, icon: CheckCircle2 },
  { key: 'without_mask', label: CLASS_STYLES.without_mask.statLabel, color: CLASS_STYLES.without_mask.color, icon: XCircle },
  { key: 'incorrect_mask', label: CLASS_STYLES.mask_weared_incorrect.statLabel, color: CLASS_STYLES.mask_weared_incorrect.color, icon: ShieldAlert },
];

export function StatCards({ statistics, caption }: StatCardsProps) {
  return (
    <section aria-label="Detection statistics">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        {CARDS.map(({ key, label, color, icon: Icon }) => (
          <div key={key} className="surface relative overflow-hidden px-4 pb-3.5 pt-4">
            <span
              aria-hidden="true"
              className="absolute inset-x-0 top-0 h-0.5"
              style={{ background: `linear-gradient(90deg, ${color}, transparent)` }}
            />
            <div className="flex items-center justify-between text-xs text-fg-muted">
              <span>{label}</span>
              <Icon className="h-4 w-4" style={{ color }} aria-hidden="true" />
            </div>
            <p className="mt-2 text-3xl font-semibold tabular-nums">
              {statistics ? formatInteger(statistics[key]) : '—'}
            </p>
          </div>
        ))}
      </div>
      {caption && <p className="mt-2 text-xs text-fg-dim">{caption}</p>}
    </section>
  );
}
