'use client';

import React from 'react';
import Link from 'next/link';
import Image from 'next/image';
import { usePathname, useRouter } from 'next/navigation';
import {
  FileText,
  User,
  Menu,
  Settings,
  LogOut,
  ChevronDown,
} from 'lucide-react';
import { Button, Dropdown } from '@/components/ui';
import { ThemeToggle } from '@/components/ThemeToggle';
import { BRANDING } from '@/lib/branding';

interface HeaderProps {
  onMenuClick?: () => void;
  user?: {
    name: string;
    email: string;
    avatar?: string;
  };
  onSignOut: () => Promise<void>;
}

const Header: React.FC<HeaderProps> = ({ onMenuClick, user, onSignOut }) => {
  const pathname = usePathname();
  const router = useRouter();

  const getPageTitle = () => {
    const titles: Record<string, string> = {
      '/': 'Dashboard',
      '/dashboard': 'Dashboard',
      '/documents': 'Documents',
      '/documents/upload': 'Upload Document',
      '/era-eob': 'ERA to EOB',
      '/tasks': 'Task Queue',
      '/settings': 'Settings',
    };
    return titles[pathname] || BRANDING.productName;
  };

  return (
    <header className="sticky top-0 z-40 bg-surface/80 backdrop-blur-lg border-b border-default">
      <div className="flex items-center justify-between h-16 px-4 lg:px-6">
        {/* Left Section */}
        <div className="flex items-center gap-4">
          {/* Mobile Menu Toggle */}
          <Button
            variant="ghost"
            size="icon"
            onClick={onMenuClick}
            aria-label="Open navigation menu"
            className="lg:hidden"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
          </Button>

          {/* Logo (Mobile) */}
          <Link
            href="/"
            aria-label={`${BRANDING.productName} home`}
            className="flex items-center gap-2 lg:hidden"
          >
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-primary-500 to-primary-700 flex items-center justify-center">
              <FileText className="w-5 h-5 text-white" aria-hidden="true" />
            </div>
          </Link>

          {/* Page Title */}
          <div className="hidden sm:block">
            <h1 className="text-h2 text-text-primary">
              {getPageTitle()}
            </h1>
          </div>
        </div>

        <div className="flex items-center gap-1">
          <ThemeToggle />

          {/* User Menu */}
          {user ? (
            <Dropdown
              align="right"
              triggerLabel={`Account menu for ${user.name}`}
              trigger={
                <span className="flex items-center gap-2 rounded-xl px-2 py-1.5 hover:bg-surface-100">
                  <div className="w-8 h-8 rounded-full bg-accent-brand-soft flex items-center justify-center">
                    {user.avatar ? (
                      <Image
                        src={user.avatar}
                        alt=""
                        width={32}
                        height={32}
                        className="w-8 h-8 rounded-full"
                      />
                    ) : (
                      <User className="w-4 h-4 text-accent-brand" aria-hidden="true" />
                    )}
                  </div>
                  <span className="hidden sm:block text-body text-text-secondary">
                    {user.name}
                  </span>
                  <ChevronDown className="hidden sm:block w-4 h-4 text-text-muted" aria-hidden="true" />
                </span>
              }
              items={[
                {
                  label: user.email,
                  disabled: true,
                },
                { divider: true, label: '' },
                {
                  label: 'Settings',
                  icon: <Settings className="w-4 h-4" />,
                  onClick: () => router.push('/settings'),
                },
                {
                  label: 'Sign out',
                  icon: <LogOut className="w-4 h-4" />,
                  onClick: async () => {
                    await onSignOut();
                    router.replace('/login');
                  },
                  danger: true,
                },
              ]}
            />
          ) : (
            <Link href="/login">
              <Button variant="primary" size="sm">
                Sign In
              </Button>
            </Link>
          )}
        </div>
      </div>
    </header>
  );
};

export default Header;
