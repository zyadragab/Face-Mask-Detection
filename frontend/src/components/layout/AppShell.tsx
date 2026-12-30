import { Menu } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Outlet, useLocation } from 'react-router-dom';
import { Brand } from '@/components/layout/Brand';
import { Sidebar } from '@/components/layout/Sidebar';

export function AppShell() {
  const [navOpen, setNavOpen] = useState(false);
  const { pathname } = useLocation();

  // Close the drawer after navigating.
  useEffect(() => setNavOpen(false), [pathname]);

  // Escape closes the drawer.
  useEffect(() => {
    if (!navOpen) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setNavOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [navOpen]);

  return (
    <div className="min-h-screen lg:pl-64">
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-line bg-ink-950/85 px-4 py-3 backdrop-blur lg:hidden">
        <Brand />
        <button
          type="button"
          onClick={() => setNavOpen(true)}
          aria-label="Open navigation"
          aria-controls="app-sidebar"
          aria-expanded={navOpen}
          className="rounded-md p-2 text-fg-muted hover:bg-ink-800 hover:text-fg"
        >
          <Menu className="h-5 w-5" />
        </button>
      </header>

      <Sidebar open={navOpen} onClose={() => setNavOpen(false)} />

      <main className="mx-auto w-full max-w-6xl px-4 py-6 sm:px-8 sm:py-9 lg:px-10">
        <Outlet />
      </main>
    </div>
  );
}
