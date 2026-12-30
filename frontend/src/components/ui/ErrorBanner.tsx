export function ErrorBanner({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <p role="alert" className="mb-5 rounded-xl border border-mask-bad/40 bg-mask-bad/10 px-4 py-3 text-sm">
      {message}
    </p>
  );
}
