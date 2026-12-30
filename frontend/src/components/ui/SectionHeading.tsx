import type { ReactNode } from 'react';

interface SectionHeadingProps {
  eyebrow?: string;
  title: string;
  description?: ReactNode;
  id?: string;
}

export function SectionHeading({ eyebrow, title, description, id }: SectionHeadingProps) {
  return (
    <div className="mb-5 max-w-2xl">
      {eyebrow && <p className="eyebrow mb-1.5">{eyebrow}</p>}
      <h2 id={id} className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">
        {title}
      </h2>
      {description && <p className="mt-1.5 text-sm leading-relaxed text-fg-muted">{description}</p>}
    </div>
  );
}
