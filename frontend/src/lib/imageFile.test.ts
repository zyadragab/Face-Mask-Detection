import { describe, expect, it } from 'vitest';
import { MAX_IMAGE_BYTES, validateImageFile } from '@/lib/imageFile';

const file = (name: string, type: string, size = 1000) => ({ name, type, size });

describe('validateImageFile', () => {
  it('accepts the formats the backend documents', () => {
    expect(validateImageFile(file('a.jpg', 'image/jpeg'))).toBeNull();
    expect(validateImageFile(file('a.png', 'image/png'))).toBeNull();
    expect(validateImageFile(file('a.bmp', 'image/bmp'))).toBeNull();
    expect(validateImageFile(file('a.webp', 'image/webp'))).toBeNull();
  });

  it('falls back to the extension only when the MIME type is empty', () => {
    expect(validateImageFile(file('PHOTO.JPEG', ''))).toBeNull();
    expect(validateImageFile(file('notes.txt', ''))).toMatch(/Unsupported/);
  });

  it('rejects other formats, even if they look like images', () => {
    expect(validateImageFile(file('a.gif', 'image/gif'))).toMatch(/Unsupported/);
    expect(validateImageFile(file('a.pdf', 'application/pdf'))).toMatch(/Unsupported/);
    expect(validateImageFile(file('fake.jpg', 'text/plain'))).toMatch(/Unsupported/);
  });

  it('rejects empty files', () => {
    expect(validateImageFile(file('a.jpg', 'image/jpeg', 0))).toMatch(/empty/);
  });

  it('enforces the 20 MB limit exactly like the backend', () => {
    expect(validateImageFile(file('a.jpg', 'image/jpeg', MAX_IMAGE_BYTES))).toBeNull();
    expect(validateImageFile(file('a.jpg', 'image/jpeg', MAX_IMAGE_BYTES + 1))).toMatch(/20 MB/);
  });
});
