import { ScanFace } from 'lucide-react';

export function Brand() {
  return (
    <div className="flex items-center gap-3">
      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-indigo-500 text-ink-950 shadow-[0_8px_22px_-10px_rgba(34,211,238,0.9)]">
        <ScanFace className="h-5 w-5" aria-hidden="true" />
      </div>
      <div className="leading-tight">
        <p className="text-[15px] font-semibold text-fg">FaceMask AI</p>
        <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-fg-dim">Computer Vision</p>
      </div>
    </div>
  );
}
