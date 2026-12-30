import { SectionHeading } from '@/components/ui/SectionHeading';

const STEPS: ReadonlyArray<{ title: string; text: string }> = [
  { title: 'Detect', text: 'YuNet finds every face in the image or frame.' },
  { title: 'Crop', text: 'Each face is cropped with a small margin and resized to 128 × 128.' },
  { title: 'Classify', text: 'FaceMaskCNN scores the three classes with softmax probabilities.' },
  { title: 'Report', text: 'Boxes, labels, confidence and counts for that image or frame.' },
];

export function Pipeline() {
  return (
    <section aria-labelledby="pipeline-heading">
      <SectionHeading id="pipeline-heading" title="Processing pipeline" />
      <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {STEPS.map(({ title, text }, index) => (
          <li key={title} className="surface p-4">
            <span className="font-mono text-xs text-cyan-300/80">{String(index + 1).padStart(2, '0')}</span>
            <h3 className="mt-1 text-sm font-semibold">{title}</h3>
            <p className="mt-1 text-xs leading-relaxed text-fg-muted">{text}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
