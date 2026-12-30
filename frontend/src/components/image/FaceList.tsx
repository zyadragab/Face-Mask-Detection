import { ClassIcon } from '@/components/detection/ClassIcon';
import { CLASS_ORDER, CLASS_STYLES, resolveFaceStyle } from '@/lib/classStyle';
import { formatPercent } from '@/lib/format';
import type { Face } from '@/types/api';

function clampPercent(value: number): number {
  return Math.min(100, Math.max(0, Number.isFinite(value) ? value : 0));
}

/** One card per detected face: predicted class, its confidence, and the softmax probability of every class. */
export function FaceList({ faces }: { faces: readonly Face[] }) {
  return (
    <ul className="space-y-2.5">
      {faces.map((face) => {
        const style = resolveFaceStyle(face);
        return (
          <li key={face.id} className="rounded-lg border border-line bg-ink-900/60 p-3">
            <div className="flex items-center gap-2.5">
              <span
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-xs font-semibold tabular-nums"
                style={{ background: `${style.color}26`, color: style.color }}
                aria-label={`Face ${face.id}`}
              >
                {face.id}
              </span>
              <ClassIcon name={face.class_name} className="h-4 w-4 shrink-0" style={{ color: style.color }} />
              <span className="min-w-0 flex-1 truncate text-sm font-medium">{style.label}</span>
              <span className="text-sm font-semibold tabular-nums" style={{ color: style.color }}>
                {formatPercent(face.confidence)}
              </span>
            </div>

            <dl className="mt-3 space-y-1.5">
              {CLASS_ORDER.map((name) => {
                const value = face.probabilities[name] ?? 0;
                const predicted = name === face.class_name;
                return (
                  <div key={name} className="grid grid-cols-[6.5rem_1fr_3rem] items-center gap-2 text-xs">
                    <dt className={predicted ? 'text-fg' : 'text-fg-muted'}>{CLASS_STYLES[name].label}</dt>
                    <dd className="contents">
                      <span className="h-1 overflow-hidden rounded-full bg-ink-600" aria-hidden="true">
                        <span
                          className="block h-full rounded-full"
                          style={{
                            width: `${clampPercent(value)}%`,
                            background: predicted ? CLASS_STYLES[name].color : '#64748B',
                          }}
                        />
                      </span>
                      <span className={`text-right tabular-nums ${predicted ? 'text-fg' : 'text-fg-muted'}`}>
                        {formatPercent(value)}
                      </span>
                    </dd>
                  </div>
                );
              })}
            </dl>
          </li>
        );
      })}
    </ul>
  );
}
