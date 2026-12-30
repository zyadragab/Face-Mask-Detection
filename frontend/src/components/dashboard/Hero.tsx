import { Camera, ImageIcon, ScanFace, Sparkles } from 'lucide-react';
import { ButtonLink } from '@/components/ui/Button';
import { CLASS_ORDER, CLASS_STYLES } from '@/lib/classStyle';

/** Decorative illustration only. It never shows (or pretends to show) a detection result. */
function DetectionIllustration() {
  const corner = 'absolute h-6 w-6 border-cyan-300/80';
  return (
    <div
      aria-hidden="true"
      className="relative mx-auto aspect-[4/3] w-full max-w-md overflow-hidden rounded-xl border border-line-strong bg-ink-950/70"
      style={{ boxShadow: '0 0 0 1px rgba(34,211,238,0.06), 0 30px 60px -30px rgba(34,211,238,0.35)' }}
    >
      <div
        className="absolute inset-0 opacity-60"
        style={{
          backgroundImage:
            'linear-gradient(rgba(148,163,184,0.07) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,0.07) 1px, transparent 1px)',
          backgroundSize: '28px 28px',
        }}
      />
      <span className={`${corner} left-4 top-4 rounded-tl-lg border-l-2 border-t-2`} />
      <span className={`${corner} right-4 top-4 rounded-tr-lg border-r-2 border-t-2`} />
      <span className={`${corner} bottom-12 left-4 rounded-bl-lg border-b-2 border-l-2`} />
      <span className={`${corner} bottom-12 right-4 rounded-br-lg border-b-2 border-r-2`} />

      <div className="absolute inset-x-6 bottom-12 top-6 overflow-hidden">
        <div
          className="absolute inset-0 animate-scan"
          style={{
            background: 'linear-gradient(180deg, transparent 72%, rgba(34,211,238,0.16) 100%)',
            borderBottom: '1px solid rgba(103,232,249,0.85)',
          }}
        />
      </div>

      <div className="absolute inset-x-0 top-6 bottom-12 flex items-center justify-center">
        <div className="flex h-24 w-24 items-center justify-center rounded-full border border-cyan-300/30 bg-cyan-400/5">
          <ScanFace className="h-12 w-12 text-cyan-300" strokeWidth={1.4} />
        </div>
      </div>

      <div className="absolute inset-x-0 bottom-3 flex flex-wrap items-center justify-center gap-2 px-3">
        {CLASS_ORDER.map((name) => {
          const style = CLASS_STYLES[name];
          return (
            <span
              key={name}
              className="rounded px-2 py-0.5 text-[11px] font-semibold"
              style={{ background: style.color, color: style.labelTextColor }}
            >
              {style.label}
            </span>
          );
        })}
      </div>
    </div>
  );
}

export function Hero() {
  return (
    <section className="relative overflow-hidden rounded-2xl border border-line bg-gradient-to-br from-ink-800/90 via-ink-900 to-ink-900 p-6 sm:p-10">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-indigo-500/10 blur-3xl"
      />
      <div className="relative grid items-center gap-10 lg:grid-cols-[1.1fr_1fr]">
        <div>
          <span className="inline-flex items-center gap-2 rounded-full border border-cyan-400/25 bg-cyan-400/5 px-3 py-1 text-xs font-medium text-cyan-200">
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            Face mask detector
          </span>
          <h1 className="mt-5 text-4xl font-semibold leading-[1.1] tracking-tight sm:text-5xl">
            See who is wearing a mask{' '}
            <span className="bg-gradient-to-r from-cyan-300 via-sky-400 to-indigo-400 bg-clip-text text-transparent">
              — in images, video and live.
            </span>
          </h1>
          <p className="mt-5 max-w-xl text-[15px] leading-relaxed text-fg-muted">
            FaceMask AI finds every face with a YuNet detector and classifies each one with a custom
            CNN as wearing a mask, not wearing one, or wearing it incorrectly — with a confidence
            score for every prediction.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <ButtonLink to="/image">
              <ImageIcon className="h-4 w-4" aria-hidden="true" />
              Analyze an image
            </ButtonLink>
            <ButtonLink to="/live" variant="secondary">
              <Camera className="h-4 w-4" aria-hidden="true" />
              Open the camera
            </ButtonLink>
          </div>
        </div>
        <DetectionIllustration />
      </div>
    </section>
  );
}
