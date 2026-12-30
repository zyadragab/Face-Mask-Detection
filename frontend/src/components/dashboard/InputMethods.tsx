import { ArrowRight, Camera, Image as ImageIcon, Video, type LucideIcon } from 'lucide-react';
import { Link } from 'react-router-dom';
import { SectionHeading } from '@/components/ui/SectionHeading';

interface Method {
  to: string;
  icon: LucideIcon;
  title: string;
  description: string;
  cta: string;
}

const METHODS: readonly Method[] = [
  {
    to: '/image',
    icon: ImageIcon,
    title: 'Image Analysis',
    description: 'Upload a photo to detect every face and see the confidence of each prediction.',
    cta: 'Analyze an image',
  },
  {
    to: '/live',
    icon: Camera,
    title: 'Live Camera',
    description: 'Stream your webcam to the backend and watch detections update in real time.',
    cta: 'Open the camera',
  },
  {
    to: '/video',
    icon: Video,
    title: 'Video Analysis',
    description: 'Upload a recording and see faces classified frame by frame as it plays.',
    cta: 'Analyze a video',
  },
];

export function InputMethods() {
  return (
    <section aria-labelledby="methods-heading">
      <SectionHeading id="methods-heading" eyebrow="Get started" title="Choose how to analyze" />
      <div className="grid gap-4 md:grid-cols-3">
        {METHODS.map(({ to, icon: Icon, title, description, cta }) => (
          <Link
            key={to}
            to={to}
            className="surface group flex flex-col p-5 transition-colors hover:border-cyan-400/40"
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-line-strong bg-ink-800 text-cyan-300">
              <Icon className="h-5 w-5" aria-hidden="true" />
            </div>
            <h3 className="mt-4 text-base font-semibold">{title}</h3>
            <p className="mt-1.5 flex-1 text-sm leading-relaxed text-fg-muted">{description}</p>
            <span className="mt-4 inline-flex items-center gap-1.5 text-sm font-medium text-cyan-300">
              {cta}
              <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" aria-hidden="true" />
            </span>
          </Link>
        ))}
      </div>
    </section>
  );
}
