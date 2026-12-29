import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiUrl, healthApi } from '@/lib/api';

const timestamp = '2026-12-29T12:00:00Z';
const summary = {
  status: 'degraded',
  timestamp,
  services: { api: 'healthy', queue: 'healthy', vlm: 'unhealthy' },
};

function reply(body: object, status = 200) {
  return new Response(JSON.stringify(body), { status });
}

afterEach(() => vi.unstubAllGlobals());

describe('health overview', () => {
  it('shows the service summary with no metrics permission', async () => {
    const fetch = vi.fn().mockResolvedValue(reply(summary));
    vi.stubGlobal('fetch', fetch);

    expect(await healthApi.overview(false)).toEqual({
      status: 'degraded',
      timestamp,
      components: {
        api: { status: 'healthy' },
        redis: { status: 'healthy' },
        vlm: { status: 'unhealthy' },
      },
    });
    expect(fetch.mock.calls.map(([url]) => url)).toEqual([apiUrl('/dashboard/summary')]);
  });

  it('returns detailed health when the server allows access', async () => {
    const detailed = { status: 'healthy', timestamp, version: '2.0', components: { workers: { status: 'healthy' } } };
    const fetch = vi.fn().mockResolvedValue(reply(detailed));
    vi.stubGlobal('fetch', fetch);

    expect(await healthApi.overview(true)).toEqual(detailed);
    expect(fetch.mock.calls.map(([url]) => url)).toEqual([apiUrl('/health/detailed')]);
  });

  it('uses the summary if access to detailed health is denied', async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(reply({ detail: 'Missing required permission' }, 403))
      .mockResolvedValueOnce(reply(summary));
    vi.stubGlobal('fetch', fetch);

    expect(await healthApi.overview(true)).toMatchObject({ status: 'degraded' });
    expect(fetch.mock.calls.map(([url]) => url)).toEqual([apiUrl('/health/detailed'), apiUrl('/dashboard/summary')]);
  });
});
