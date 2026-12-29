'use client';

import { AppLayout } from '@/components/layout';
import { Card, CardContent, CardHeader } from '@/components/ui';
import { useAuthStore } from '@/store/authStore';

export default function SettingsPage() {
  const user = useAuthStore((state) => state.user);

  return (
    <AppLayout>
      <div className="max-w-4xl mx-auto space-y-6">
        <h1 className="text-2xl font-bold text-surface-900">Settings</h1>
        <Card variant="elevated" padding="md">
          <CardHeader title="Account" />
          {user && (
            <CardContent className="mt-4">
              <dl className="grid gap-4 sm:grid-cols-2">
                <div>
                  <dt className="text-sm text-surface-500">Username</dt>
                  <dd className="font-medium text-surface-900">{user.username}</dd>
                </div>
                <div>
                  <dt className="text-sm text-surface-500">Email</dt>
                  <dd className="font-medium text-surface-900 break-words">{user.email}</dd>
                </div>
                <div>
                  <dt className="text-sm text-surface-500">Roles</dt>
                  <dd className="font-medium text-surface-900">{user.roles.join(', ') || 'None'}</dd>
                </div>
              </dl>
            </CardContent>
          )}
        </Card>
      </div>
    </AppLayout>
  );
}
