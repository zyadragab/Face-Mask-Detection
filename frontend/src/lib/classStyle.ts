import type { ClassName, Face, Statistics } from '@/types/api';

export interface ClassStyle {
  name: ClassName;
  classIndex: number;
  /** UI wording used everywhere (boxes, lists, cards). */
  label: string;
  /** Wording of the statistics cards. */
  statLabel: string;
  /** Exact class color from the project specification. */
  color: string;
  /** Readable text color on top of `color` (matches the backend's drawn labels). */
  labelTextColor: string;
  statKey: keyof Omit<Statistics, 'total_faces'>;
  description: string;
}

export const CLASS_ORDER: readonly ClassName[] = [
  'with_mask',
  'without_mask',
  'mask_weared_incorrect',
];

/** Single source of truth for class wording and colors. Class ids come from the backend and are never remapped. */
export const CLASS_STYLES: Record<ClassName, ClassStyle> = {
  with_mask: {
    name: 'with_mask',
    classIndex: 0,
    label: 'With Mask',
    statLabel: 'With Mask',
    color: '#00C800',
    labelTextColor: '#000000',
    statKey: 'with_mask',
    description: 'A mask is worn correctly, covering the nose and mouth.',
  },
  without_mask: {
    name: 'without_mask',
    classIndex: 1,
    label: 'Without Mask',
    statLabel: 'Without Mask',
    color: '#E60000',
    labelTextColor: '#FFFFFF',
    statKey: 'without_mask',
    description: 'No face mask is worn.',
  },
  mask_weared_incorrect: {
    name: 'mask_weared_incorrect',
    classIndex: 2,
    label: 'Incorrect Mask',
    statLabel: 'Incorrect Mask',
    color: '#FF8C00',
    labelTextColor: '#000000',
    statKey: 'incorrect_mask',
    description: 'A mask is present but is not covering the nose and mouth properly.',
  },
};

export interface ResolvedFaceStyle {
  label: string;
  color: string;
  labelTextColor: string;
}

/**
 * Style of a face from its class name. An unknown class name (should never happen: the
 * classifier has exactly three classes) falls back to the backend-provided label and color.
 */
export function resolveFaceStyle(face: Pick<Face, 'class_name' | 'label' | 'color'>): ResolvedFaceStyle {
  const known = (CLASS_STYLES as Record<string, ClassStyle | undefined>)[face.class_name];
  if (known) return known;
  return { label: face.label, color: face.color || '#94A3B8', labelTextColor: '#FFFFFF' };
}
