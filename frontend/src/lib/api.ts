import type {
  AsyncProcessResponse,
  DashboardMetrics,
  EobDraft,
  EobOptions,
  ExportFormat,
  ExtractionMode,
  HealthResponse,
  LoginRequest,
  LoginResponse,
  PreviewResponse,
  ProcessingPriority,
  ProcessResponse,
  QueueStats,
  RecentActivity,
  SchemaInfo,
  TaskStatus,
  TaskStatusResponse,
  User,
  WorkerStatus,
} from '@/types/api';

const configuredUrl = (process.env.NEXT_PUBLIC_API_URL || '/api').replace(/\/+$/, '');
const apiBase = configuredUrl.endsWith('/api/v1')
  ? configuredUrl
  : `${configuredUrl}${configuredUrl.endsWith('/api') ? '/v1' : '/api/v1'}`;

const accessTokenKey = 'access_token';
const refreshTokenKey = 'refresh_token';

export class ApiError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message);
    this.name = 'ApiError';
  }
}

export function getAccessToken(): string | null {
  return typeof window === 'undefined' ? null : window.localStorage.getItem(accessTokenKey);
}

export function apiUrl(path: string): string {
  return `${apiBase}${path}`;
}

function documentPath(processingId: string): string {
  return `/documents/${encodeURIComponent(processingId)}`;
}

type RequestOptions = {
  method?: 'GET' | 'POST' | 'DELETE';
  body?: object;
  authenticated?: boolean;
};

async function requestResponse(path: string, options: RequestOptions = {}): Promise<Response> {
  const { method = 'GET', body, authenticated = true } = options;
  const headers = new Headers({ Accept: 'application/json' });
  const token = authenticated ? getAccessToken() : null;
  if (token) headers.set('Authorization', `Bearer ${token}`);
  if (authenticated && method !== 'GET' && typeof document !== 'undefined') {
    const csrfCookie = document.cookie.split('; ').find((cookie) => cookie.startsWith('csrf_token='));
    if (csrfCookie) headers.set('X-CSRF-Token', csrfCookie.slice('csrf_token='.length));
  }

  let requestBody: BodyInit | undefined;
  if (body instanceof FormData) {
    requestBody = body;
  } else if (body) {
    headers.set('Content-Type', 'application/json');
    requestBody = JSON.stringify(body);
  }

  const response = await fetch(apiUrl(path), {
    method,
    headers,
    body: requestBody,
    credentials: 'include',
    cache: 'no-store',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => null);
    const detail = error?.detail;
    const message = typeof detail === 'string' ? detail : detail?.message ?? error?.message;
    throw new ApiError(response.status, message || `Request failed (HTTP ${response.status})`);
  }

  return response;
}

export async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  return (await requestResponse(path, options)).json();
}

export const authApi = {
  async login(credentials: LoginRequest): Promise<LoginResponse> {
    const tokens = await requestJson<LoginResponse>('/auth/login', {
      method: 'POST', body: credentials, authenticated: false,
    });
    window.localStorage.setItem(accessTokenKey, tokens.access_token);
    window.localStorage.setItem(refreshTokenKey, tokens.refresh_token);
    return tokens;
  },

  signup(body: LoginRequest & { email: string; confirm_password: string }) {
    return requestJson<{ message: string }>('/auth/signup', {
      method: 'POST', body, authenticated: false,
    });
  },

  getCurrentUser: () => requestJson<User>('/auth/me'),

  async logout() {
    try {
      await requestJson('/auth/logout', { method: 'POST' });
    } finally {
      window.localStorage.removeItem(accessTokenKey);
      window.localStorage.removeItem(refreshTokenKey);
    }
  },
};

type UploadOptions = {
  schema_name?: string;
  export_format?: ExportFormat;
  priority?: ProcessingPriority;
  mask_phi?: boolean;
  extraction_mode?: ExtractionMode;
  profile_override?: string;
  modality_override?: string[];
};

type DownloadFormat = 'json' | 'excel' | 'markdown' | 'fhir';

function normalizeDocument(result: ProcessResponse): ProcessResponse {
  return { ...result, status: normalizeStatus(result.status) };
}

async function getDocument(processingId: string, maskPhi = false): Promise<ProcessResponse> {
  return normalizeDocument(await requestJson<ProcessResponse>(`${documentPath(processingId)}?mask_phi=${maskPhi}`));
}

async function markdown(processingId: string, maskPhi: boolean): Promise<string> {
  const preview = await requestJson<PreviewResponse>(
    `${documentPath(processingId)}/preview?mask_phi=${maskPhi}`, { method: 'POST' },
  );
  return preview.content;
}

async function exportDocument(processingId: string, format: DownloadFormat, maskPhi = false): Promise<Blob> {
  const response = await requestResponse(`${documentPath(processingId)}/export?format=${format}&mask_phi=${maskPhi}`);
  return response.blob();
}

export const documentsApi = {
  get: getDocument,

  async listRecent(): Promise<ProcessResponse[]> {
    return (await requestJson<ProcessResponse[]>('/documents')).map(normalizeDocument);
  },

  async delete(processingId: string): Promise<void> {
    await requestJson(documentPath(processingId), { method: 'DELETE' });
  },

  reprocess: (processingId: string) =>
    requestJson<AsyncProcessResponse>(`${documentPath(processingId)}/reprocess`, { method: 'POST' }),

  upload(file: File, options: UploadOptions) {
    const body = new FormData();
    body.append('file', file);
    for (const [key, value] of Object.entries(options)) {
      if (value === undefined) continue;
      body.append(key, Array.isArray(value) ? JSON.stringify(value) : String(value));
    }
    return requestJson<AsyncProcessResponse>('/documents/upload', { method: 'POST', body });
  },

  export: exportDocument,
};

export const previewApi = { markdown };

function saveDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  try {
    link.click();
  } finally {
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}

export const exportApi = {
  async download(processingId: string, format: DownloadFormat, maskPhi = false): Promise<void> {
    const blob = await exportDocument(processingId, format, maskPhi);
    const extension = { json: 'json', excel: 'xlsx', markdown: 'md', fhir: 'fhir.json' }[format];
    saveDownload(blob, `${processingId}.${extension}`);
  },
};

export const schemaApi = {
  async list(): Promise<SchemaInfo[]> {
    const result = await requestJson<{ schemas: SchemaInfo[] }>('/schemas');
    return result.schemas;
  },
};

type DashboardResponse = {
  processing: Pick<DashboardMetrics, 'completed_tasks_today' | 'failed_tasks_today'>;
  queue: Pick<DashboardMetrics, 'active_tasks' | 'pending_tasks'>;
};

export const dashboardApi = {
  async getMetrics(): Promise<DashboardMetrics> {
    const { processing, queue } = await requestJson<DashboardResponse>('/dashboard/metrics');
    return {
      ...processing,
      ...queue,
    };
  },

  getActivity: (limit: number) => requestJson<RecentActivity[]>(`/dashboard/activity?limit=${limit}`),
};

export const healthApi = {
  detailed: () => requestJson<HealthResponse>('/health/detailed'),
  async overview(includeDetails: boolean): Promise<Omit<HealthResponse, 'version'> & { version?: string }> {
    if (includeDetails) {
      try {
        return await healthApi.detailed();
      } catch (error) {
        if (!(error instanceof ApiError) || ![401, 403].includes(error.status)) throw error;
      }
    }

    const { status, timestamp, services } = await requestJson<{
      status: 'operational' | 'degraded';
      timestamp: string;
      services: Record<'api' | 'queue' | 'vlm', HealthResponse['components'][string]['status']>;
    }>('/dashboard/summary');
    return {
      status: status === 'operational' ? 'healthy' : 'degraded',
      timestamp,
      components: {
        api: { status: services.api },
        redis: { status: services.queue },
        vlm: { status: services.vlm, message: services.vlm === 'healthy' ? 'Model catalog reachable.' : undefined },
      },
    };
  },
};

export const eraEobApi = {
  options: () => requestJson<EobOptions>('/era-eob/options'),
  generate: (body: FormData) => requestJson<EobDraft>('/era-eob/draft', { method: 'POST', body }),
  async download({ body, format, claimNumber }: { body: FormData; format: 'pdf' | 'html'; claimNumber: number }) {
    const response = await requestResponse(`/era-eob/draft?download=${format}&claim_number=${claimNumber}`, { method: 'POST', body });
    saveDownload(await response.blob(), `eob-draft-claim-${claimNumber}.${format}`);
  },
};

function normalizeStatus(status: string): TaskStatus {
  return status.toLowerCase() as TaskStatus;
}

async function listTasks(path: '/tasks/active' | '/tasks/history'): Promise<TaskStatusResponse[]> {
  const tasks = await requestJson<TaskStatusResponse[]>(path);
  return tasks.map((task) => ({ ...task, status: normalizeStatus(task.status) }));
}

export const tasksApi = {
  list: () => listTasks('/tasks/history'),
  listActive: () => listTasks('/tasks/active'),

  async cancel(taskId: string): Promise<'cancelling' | 'cancelled'> {
    const result = await requestJson<{ cancelled: boolean; status?: TaskStatus; reason: string }>(
      `/tasks/${encodeURIComponent(taskId)}`, { method: 'DELETE' },
    );
    if (result.status === 'cancelling') return 'cancelling';
    if (!result.cancelled) throw new ApiError(409, result.reason || 'The task could not be cancelled.');
    return 'cancelled';
  },

};

export const queueApi = {
  async getStats(): Promise<QueueStats[]> {
    const queues = await requestJson<QueueStats[]>('/queue/stats');
    return queues.map((queue) => ({
      ...queue,
      completed: queue.completed ?? 0,
      reserved: queue.reserved ?? 0,
      scheduled: queue.scheduled ?? 0,
    }));
  },

  async getWorkers(): Promise<WorkerStatus[]> {
    const workers = await requestJson<WorkerStatus[]>('/queue/workers');
    return workers.map((worker) => ({ ...worker, failed: worker.failed ?? 0 }));
  },
};
