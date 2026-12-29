import { act } from 'react';
import { hydrateRoot, type Root } from 'react-dom/client';
import { renderToString } from 'react-dom/server';
import { waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import ProtectedRoute from '@/components/auth/ProtectedRoute';
import { Providers } from '@/components/providers';
import { authApi, getAccessToken } from '@/lib/api';
import { useAuthStore } from '@/store/authStore';

const { replace } = vi.hoisted(() => ({ replace: vi.fn() }));

vi.mock('next/navigation', () => ({ useRouter: () => ({ replace }) }));

vi.mock('@/lib/api', () => ({
  authApi: { getCurrentUser: vi.fn() },
  getAccessToken: vi.fn(),
}));

it('hydrates a protected page when only the browser has an access token', async () => {
  useAuthStore.setState({ user: null, isAuthenticated: false, isLoading: false });
  vi.mocked(getAccessToken).mockReturnValue(null);
  vi.mocked(authApi.getCurrentUser).mockResolvedValue({
    user_id: 'sample-user',
    username: 'sample-user',
    email: 'sample@example.com',
    roles: [],
    permissions: [],
  });

  const page = (
    <Providers>
      <ProtectedRoute>Protected content</ProtectedRoute>
    </Providers>
  );
  const container = document.createElement('div');
  container.innerHTML = renderToString(page);
  document.body.appendChild(container);

  const onRecoverableError = vi.fn();
  let root: Root | undefined;
  try {
    vi.mocked(getAccessToken).mockReturnValue('saved-browser-token');
    await act(async () => {
      root = hydrateRoot(container, page, { onRecoverableError });
    });

    await waitFor(() => expect(container).toHaveTextContent('Protected content'));
    expect(onRecoverableError).not.toHaveBeenCalled();
    expect(replace).not.toHaveBeenCalled();
  } finally {
    await act(async () => root?.unmount());
    container.remove();
    useAuthStore.setState({ user: null, isAuthenticated: false, isLoading: false });
  }
});
