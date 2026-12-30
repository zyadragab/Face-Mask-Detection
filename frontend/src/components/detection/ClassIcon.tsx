import { ShieldAlert, ShieldCheck, ShieldX, type LucideProps } from 'lucide-react';
import type { ClassName } from '@/types/api';

const ICONS = {
  with_mask: ShieldCheck,
  without_mask: ShieldX,
  mask_weared_incorrect: ShieldAlert,
} as const;

export function ClassIcon({ name, ...props }: { name: ClassName } & LucideProps) {
  const Icon = ICONS[name];
  return <Icon aria-hidden="true" {...props} />;
}
