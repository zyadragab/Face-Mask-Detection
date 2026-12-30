import type { ChangeEvent, ReactNode } from 'react';
import { buttonClasses } from '@/components/ui/Button';
import { cx } from '@/lib/cx';
import { IMAGE_ACCEPT_ATTRIBUTE } from '@/lib/imageFile';

interface FileInputButtonProps {
  onFile: (file: File) => void;
  disabled?: boolean;
  className?: string;
  children: ReactNode;
}

/** A button-styled <label> that opens the file picker (used to replace the selected image). */
export function FileInputButton({ onFile, disabled, className, children }: FileInputButtonProps) {
  const onChange = (event: ChangeEvent<HTMLInputElement>) => {
    const picked = event.target.files?.[0];
    event.target.value = '';
    if (picked) onFile(picked);
  };
  return (
    <label
      className={cx(
        buttonClasses('secondary'),
        'cursor-pointer focus-within:outline focus-within:outline-2 focus-within:outline-cyan-400',
        disabled && 'pointer-events-none cursor-not-allowed opacity-50',
        className,
      )}
    >
      <input type="file" accept={IMAGE_ACCEPT_ATTRIBUTE} onChange={onChange} disabled={disabled} className="sr-only" />
      {children}
    </label>
  );
}
