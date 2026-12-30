import type { LucideIcon } from 'lucide-react';

interface PageHeaderProps {
  icon: LucideIcon;
  eyebrow: string;
  title: string;
  description: string;
}

export function PageHeader({ icon: Icon, eyebrow, title, description }: PageHeaderProps) {
  return (
    <header className="mb-7 flex items-start gap-4">
      <div className="mt-1 flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border border-line-strong bg-ink-800/80 text-cyan-300">
        <Icon className="h-5 w-5" aria-hidden="true" />
      </div>
      <div className="min-w-0">
        <p className="eyebrow">{eyebrow}</p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight">{title}</h1>
        <p className="mt-2 max-w-xl text-sm leading-relaxed text-fg-muted">{description}</p>
      </div>
    </header>
  );
}
