import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { cx } from '@/lib/cx';

type Variant = 'primary' | 'secondary' | 'ghost';

export function buttonClasses(variant: Variant = 'primary', className?: string): string {
  return cx(
    'inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-sm font-semibold',
    'transition-[filter,background-color,border-color,color] duration-150',
    'disabled:cursor-not-allowed disabled:opacity-50',
    variant === 'primary' &&
      'bg-gradient-to-r from-cyan-400 to-blue-500 text-ink-950 shadow-[0_8px_24px_-12px_rgba(34,211,238,0.7)] hover:brightness-110',
    variant === 'secondary' &&
      'border border-line-strong bg-ink-800/60 text-fg hover:border-cyan-400/50 hover:bg-ink-700/70',
    variant === 'ghost' && 'text-fg-muted hover:bg-ink-800 hover:text-fg',
    className,
  );
}

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
}

export function Button({ variant = 'primary', className, type = 'button', ...props }: ButtonProps) {
  return <button type={type} className={buttonClasses(variant, className)} {...props} />;
}

interface ButtonLinkProps {
  to: string;
  variant?: Variant;
  className?: string;
  children: ReactNode;
}

export function ButtonLink({ to, variant = 'primary', className, children }: ButtonLinkProps) {
  return (
    <Link to={to} className={buttonClasses(variant, className)}>
      {children}
    </Link>
  );
}
