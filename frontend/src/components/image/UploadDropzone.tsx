import { ImagePlus, UploadCloud } from 'lucide-react';
import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { buttonClasses } from '@/components/ui/Button';
import { cx } from '@/lib/cx';
import { IMAGE_ACCEPT_ATTRIBUTE, MAX_IMAGE_MB } from '@/lib/imageFile';

interface UploadDropzoneProps {
  onFile: (file: File) => void;
}

/** Drag-and-drop area. The whole zone is a <label> for a visually hidden file input, so it also works by keyboard. */
export function UploadDropzone({ onFile }: UploadDropzoneProps) {
  const [dragging, setDragging] = useState(false);
  const depth = useRef(0); // dragenter/dragleave also fire for child elements

  const onChange = (event: ChangeEvent<HTMLInputElement>) => {
    const picked = event.target.files?.[0];
    event.target.value = ''; // picking the same file again must fire a change
    if (picked) onFile(picked);
  };

  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    depth.current = 0;
    setDragging(false);
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) onFile(dropped);
  };

  return (
    <label
      onDragEnter={(event) => {
        event.preventDefault();
        depth.current += 1;
        setDragging(true);
      }}
      onDragOver={(event) => event.preventDefault()}
      onDragLeave={() => {
        depth.current = Math.max(0, depth.current - 1);
        if (depth.current === 0) setDragging(false);
      }}
      onDrop={onDrop}
      className={cx(
        'surface flex cursor-pointer flex-col items-center justify-center gap-4 border-dashed px-6 py-16 text-center',
        'transition-colors focus-within:border-cyan-400/60',
        dragging ? 'border-cyan-400 bg-cyan-400/5' : 'hover:border-line-strong',
      )}
    >
      <input
        type="file"
        accept={IMAGE_ACCEPT_ATTRIBUTE}
        onChange={onChange}
        className="sr-only"
        aria-label="Choose an image to analyze"
      />
      <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-line-strong bg-ink-800/80 text-cyan-300">
        <UploadCloud className="h-6 w-6" aria-hidden="true" />
      </div>
      <div>
        <p className="text-base font-medium">{dragging ? 'Drop the image to select it' : 'Drag and drop an image here'}</p>
        <p className="mt-1.5 text-sm text-fg-muted">
          JPEG, PNG, BMP or WebP, up to {MAX_IMAGE_MB} MB. Every face in the image is detected and classified.
        </p>
      </div>
      <span className={buttonClasses('primary')}>
        <ImagePlus className="h-4 w-4" aria-hidden="true" />
        Choose image
      </span>
    </label>
  );
}
