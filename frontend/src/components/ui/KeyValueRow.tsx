import type { ReactNode } from 'react';

export function KeyValueList({ children }: { children: ReactNode }) {
  return <dl className="divide-y divide-line">{children}</dl>;
}

interface KeyValueRowProps {
  label: string;
  children: ReactNode;
}

export function KeyValueRow({ label, children }: KeyValueRowProps) {
  return (
    <div className="flex items-baseline justify-between gap-6 py-2.5 text-sm">
      <dt className="shrink-0 text-fg-muted">{label}</dt>
      <dd className="text-right font-medium text-fg">{children}</dd>
    </div>
  );
}
