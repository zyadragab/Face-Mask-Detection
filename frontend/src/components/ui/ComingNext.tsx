import { Hammer } from 'lucide-react';

/** Honest placeholder for pages that are built in a later phase (no fake data). */
export function ComingNext({ phase, children }: { phase: string; children: string }) {
  return (
    <div className="surface flex items-start gap-4 border-dashed p-6">
      <Hammer className="mt-0.5 h-5 w-5 shrink-0 text-fg-dim" aria-hidden="true" />
      <div>
        <p className="text-sm font-medium">Not implemented yet — {phase}</p>
        <p className="mt-1 text-sm leading-relaxed text-fg-muted">{children}</p>
      </div>
    </div>
  );
}
