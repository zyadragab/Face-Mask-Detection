import { ClassIcon } from '@/components/detection/ClassIcon';
import { SectionHeading } from '@/components/ui/SectionHeading';
import { CLASS_ORDER, CLASS_STYLES } from '@/lib/classStyle';

export function MaskConditions() {
  return (
    <section aria-labelledby="classes-heading">
      <SectionHeading
        id="classes-heading"
        eyebrow="Detection classes"
        title="Three mask conditions"
        description="Every detected face is assigned exactly one of these classes. The same colors are used for boxes and labels everywhere in the app."
      />
      <div className="grid gap-4 md:grid-cols-3">
        {CLASS_ORDER.map((name) => {
          const style = CLASS_STYLES[name];
          return (
            <article
              key={name}
              className="surface relative overflow-hidden p-5 pl-6"
            >
              <span
                aria-hidden="true"
                className="absolute inset-y-0 left-0 w-1"
                style={{ background: style.color }}
              />
              <div className="flex items-center gap-3">
                <div
                  className="flex h-10 w-10 items-center justify-center rounded-lg"
                  style={{ background: `${style.color}1F`, color: style.color }}
                >
                  <ClassIcon name={name} className="h-5 w-5" />
                </div>
                <div>
                  <h3 className="text-base font-semibold">{style.label}</h3>
                  <p className="font-mono text-[11px] text-fg-dim">
                    {name} · class {style.classIndex}
                  </p>
                </div>
              </div>
              <p className="mt-3 text-sm leading-relaxed text-fg-muted">{style.description}</p>
            </article>
          );
        })}
      </div>
    </section>
  );
}
