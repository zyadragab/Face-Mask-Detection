import { Camera, Image as ImageIcon, LayoutDashboard, Video, type LucideIcon } from 'lucide-react';

export interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  end?: boolean;
}

export const NAV_ITEMS: readonly NavItem[] = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/image', label: 'Image Analysis', icon: ImageIcon },
  { to: '/live', label: 'Live Camera', icon: Camera },
  { to: '/video', label: 'Video Analysis', icon: Video },
];
