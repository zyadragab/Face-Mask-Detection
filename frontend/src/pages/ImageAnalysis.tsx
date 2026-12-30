import { AlertCircle, Image as ImageIcon, Loader2, RefreshCw, ScanSearch, Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { StatCards } from '@/components/detection/StatCards';
import { FaceList } from '@/components/image/FaceList';
import { FileInputButton } from '@/components/image/FileInputButton';
import { ImageStage } from '@/components/image/ImageStage';
import { NoFaceState } from '@/components/image/NoFaceState';
import { UploadDropzone } from '@/components/image/UploadDropzone';
import { ViewToggle, type ImageView } from '@/components/image/ViewToggle';
import { Button } from '@/components/ui/Button';
import { PageHeader } from '@/components/ui/PageHeader';
import { useImageAnalysis } from '@/hooks/useImageAnalysis';
import { formatFileSize, formatInteger } from '@/lib/format';

export default function ImageAnalysis() {
  const { status, file, previewUrl, result, error, selectFile, clear, analyze } = useImageAnalysis();
  const [view, setView] = useState<ImageView>('annotated');

  // Every new result starts on the annotated view.
  useEffect(() => {
    if (result) setView('annotated');
  }, [result]);

  const analyzing = status === 'analyzing';
  const done = status === 'done' && result !== null;
  const hasFaces = done && result.faces.length > 0;
  const noFaces = done && result.faces.length === 0;

  const meta = [
    file ? formatFileSize(file.size) : null,
    done ? `${formatInteger(result.frame_width)}×${formatInteger(result.frame_height)}px` : null,
    done ? `${Math.round(result.processing_time_ms)} ms` : null,
  ].filter(Boolean);

  return (
    <>
      <PageHeader
        icon={ImageIcon}
        eyebrow="Input method 1"
        title="Image Analysis"
        description="Upload a photo and detect every face, classify its mask condition, and review the confidence of each prediction."
      />

      {error && (
        <div
          role="alert"
          className="mb-5 flex items-start gap-3 rounded-xl border border-mask-bad/40 bg-mask-bad/10 px-4 py-3 text-sm"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
          <p>{error}</p>
        </div>
      )}

      {!file && <UploadDropzone onFile={selectFile} />}

      {file && (
        <div className="space-y-5">
          {hasFaces && <StatCards statistics={result.statistics} caption="Summary for this image." />}

          <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_21rem]">
            <section className="surface min-w-0 p-4" aria-label="Image preview">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium" title={file.name}>
                    {file.name}
                  </p>
                  <p className="mt-0.5 text-xs text-fg-dim">{meta.join(' · ')}</p>
                </div>
                {hasFaces && <ViewToggle value={view} onChange={setView} />}
              </div>
              <ImageStage
                src={previewUrl}
                alt={`Selected image: ${file.name}`}
                faces={hasFaces ? result.faces : null}
                frame={hasFaces ? { width: result.frame_width, height: result.frame_height } : null}
                showOverlay={view === 'annotated'}
                busy={analyzing}
              />
            </section>

            <aside className="space-y-5">
              <section className="surface p-4" aria-label="Result">
                {noFaces ? (
                  <>
                    <NoFaceState />
                    <Button variant="secondary" className="mt-4 w-full" onClick={clear}>
                      <RefreshCw className="h-4 w-4" aria-hidden="true" />
                      Upload another image
                    </Button>
                  </>
                ) : done ? (
                  <>
                    <h2 className="text-sm font-semibold">Result</h2>
                    <p className="mt-1 text-sm text-fg-muted">
                      Analysis complete. Choose another image to run again.
                    </p>
                    <Button variant="secondary" className="mt-4 w-full" onClick={clear}>
                      <RefreshCw className="h-4 w-4" aria-hidden="true" />
                      Analyze another image
                    </Button>
                  </>
                ) : (
                  <>
                    <h2 className="text-sm font-semibold">Ready to analyze</h2>
                    <p className="mt-1 text-sm text-fg-muted">
                      Check the preview, then run the analysis. You can replace or remove the image first.
                    </p>
                    <Button className="mt-4 w-full" onClick={analyze} disabled={analyzing}>
                      {analyzing ? (
                        <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                      ) : (
                        <ScanSearch className="h-4 w-4" aria-hidden="true" />
                      )}
                      {analyzing ? 'Analyzing…' : error ? 'Try again' : 'Analyze image'}
                    </Button>
                    <div className="mt-2 grid grid-cols-2 gap-2">
                      <FileInputButton onFile={selectFile} disabled={analyzing}>
                        Replace
                      </FileInputButton>
                      <Button variant="ghost" onClick={clear} disabled={analyzing}>
                        <Trash2 className="h-4 w-4" aria-hidden="true" />
                        Remove
                      </Button>
                    </div>
                  </>
                )}
              </section>

              {hasFaces && (
                <section className="surface p-4" aria-label="Detected faces">
                  <h2 className="mb-3 flex items-baseline gap-2 text-sm font-semibold">
                    Detected faces
                    <span className="text-xs font-normal text-fg-muted">{result.faces.length}</span>
                  </h2>
                  <FaceList faces={result.faces} />
                  <p className="mt-3 text-xs leading-relaxed text-fg-dim">
                    Confidence is the model’s softmax output, not a guarantee that the prediction is correct.
                  </p>
                </section>
              )}
            </aside>
          </div>
        </div>
      )}
    </>
  );
}
