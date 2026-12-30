import { X } from 'lucide-react';
import { NavLink } from 'react-router-dom';
import { Brand } from '@/components/layout/Brand';
import { BackendStatus } from '@/components/layout/BackendStatus';
import { NAV_ITEMS } from '@/config/navigation';
import { cx } from '@/lib/cx';

interface SidebarProps {
  open: boolean;
  onClose: () => void;
}

export function Sidebar({ open, onClose }: SidebarProps) {
  return (
    <>
      {/* Backdrop (small screens only) */}
      <div
        aria-hidden="true"
        onClick={onClose}
        className={cx(
          'fixed inset-0 z-30 bg-black/60 backdrop-blur-[2px] transition-opacity lg:hidden',
          open ? 'opacity-100' : 'pointer-events-none opacity-0',
        )}
      />

      <aside
        id="app-sidebar"
        aria-label="Main navigation"
        className={cx(
          'fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-line bg-ink-900/95 px-4 pb-4 pt-5 backdrop-blur',
          'transition-[transform,visibility] duration-200 motion-reduce:transition-none',
          'lg:visible lg:translate-x-0',
          open ? 'visible translate-x-0' : 'invisible -translate-x-full',
        )}
      >
        <div className="mb-7 flex items-center justify-between px-1">
          <Brand />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close navigation"
            className="rounded-md p-1.5 text-fg-muted hover:bg-ink-800 hover:text-fg lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex flex-1 flex-col gap-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                cx(
                  'relative flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors',
                  isActive ? 'bg-ink-700/70 text-white' : 'text-fg-muted hover:bg-ink-800 hover:text-fg',
                )
              }
            >
              {({ isActive }) => (
                <>
                  {isActive && (
                    <span aria-hidden="true" className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-cyan-400" />
                  )}
                  <Icon className={cx('h-4 w-4', isActive && 'text-cyan-300')} aria-hidden="true" />
                  {label}
                </>
              )}
            </NavLink>
          ))}
        </nav>

        <BackendStatus />
      </aside>
    </>
  );
}
