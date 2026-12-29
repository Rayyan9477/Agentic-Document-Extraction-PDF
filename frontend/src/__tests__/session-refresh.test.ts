import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiUrl, eraEobApi } from '@/lib/api';
import { getAccessToken, startBrowserSession } from '@/lib/browserSession';
import { useAuthStore } from '@/store/authStore';

const tokens = (label: string) => ({
  access_token: `access-${label}`, refresh_token: `refresh-${label}`, token_type: 'bearer', expires_in: 1800,
});
const reply = (body: object, status = 200) => new Response(JSON.stringify(body), { status });

beforeEach(() => {
  localStorage.clear();
  // Upgrade a saved login that predates automatic renewal.
  localStorage.setItem('access_token', 'access-old');
  localStorage.setItem('refresh_token', 'refresh-old');
});

afterEach(() => {
  vi.unstubAllGlobals();
  useAuthStore.getState().logout();
  localStorage.clear();
});

describe('browser session renewal', () => {
  it('rotates both tokens and retries the same ERA upload after a 401', async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(reply({ detail: 'Token has expired' }, 401))
      .mockResolvedValueOnce(reply(tokens('new')))
      .mockResolvedValueOnce(reply({ outcome: 'passed' }));
    vi.stubGlobal('fetch', fetch);
    const body = new FormData();
    body.set('file', new File(['synthetic'], 'fixture.835'));

    await expect(eraEobApi.generate(body)).resolves.toMatchObject({ outcome: 'passed' });
    expect(fetch).toHaveBeenNthCalledWith(2, apiUrl('/auth/refresh'), expect.objectContaining({
      body: JSON.stringify({ refresh_token: 'refresh-old' }),
    }));
    expect(fetch.mock.calls[2][1].headers.get('Authorization')).toBe('Bearer access-new');
    expect(fetch.mock.calls[2][1].body).toBe(body);
    expect(localStorage.getItem('refresh_token')).toBe('refresh-new');
  });

  it('uses one refresh for concurrent requests', async () => {
    const fetch = vi.fn(async (url: string, init: RequestInit) => {
      if (url === apiUrl('/auth/refresh')) return reply(tokens('new'));
      return new Headers(init.headers).get('Authorization') === 'Bearer access-old'
        ? reply({}, 401)
        : reply({ fields: [], presets: [] });
    });
    vi.stubGlobal('fetch', fetch);

    await Promise.all([eraEobApi.options(), eraEobApi.options()]);
    expect(fetch.mock.calls.filter(([url]) => url === apiUrl('/auth/refresh'))).toHaveLength(1);
    expect(fetch.mock.calls).toHaveLength(5);
  });

  it('does not retry an old request or replace credentials after a new sign-in', async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(reply({}, 401))
      .mockImplementationOnce(async () => {
        startBrowserSession(tokens('another-user'));
        return reply(tokens('late-refresh'));
      });
    vi.stubGlobal('fetch', fetch);

    await expect(eraEobApi.options()).rejects.toMatchObject({ status: 401 });
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(getAccessToken()).toBe('access-another-user');
  });

  it('ends an expired session only if refresh is rejected by the server', async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(reply({}, 401))
      .mockResolvedValueOnce(reply({}, 503))
      .mockResolvedValueOnce(reply({}, 401))
      .mockResolvedValueOnce(reply({}, 401));
    vi.stubGlobal('fetch', fetch);

    await expect(eraEobApi.options()).rejects.toMatchObject({ status: 503 });
    expect(getAccessToken()).toBe('access-old');
    await expect(eraEobApi.options()).rejects.toMatchObject({ status: 401 });
    expect(getAccessToken()).toBeNull();
    expect(localStorage.getItem('refresh_token')).toBeNull();
    expect(fetch).toHaveBeenCalledTimes(4);
  });
});
