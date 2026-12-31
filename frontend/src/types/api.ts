// API Types for PDF Document Extraction System

// Enums
export type TaskStatus =
  | 'pending'
  | 'started'
  | 'processing'
  | 'validating'
  | 'exporting'
  | 'completed'
  | 'failed'
  | 'retrying'
  | 'cancelling'
  | 'cancelled';

export type ConfidenceLevel = 'high' | 'medium' | 'low';

export type ExportFormat = 'json' | 'excel' | 'markdown' | 'both' | 'all';

export type ExtractionMode = 'single' | 'multi' | 'auto';

export type ProcessingPriority = 'low' | 'normal' | 'high';

export type PreviewStyle = 'simple' | 'detailed' | 'summary' | 'technical';

export interface EobOptions {
  fields: { id: string; label: string }[];
  presets: { id: string; label: string; fields: string[] }[];
  code_references: { adjustments: string; remarks: string };
}

export interface EobInstructionPreview {
  fields: string[];
  unresolved: string[];
}

export interface EobEntry {
  value: string;
  source: string;
  explanation?: string;
  origin?: 'extracted' | 'recovered' | 'calculated';
  evidence?: {
    raw: string;
    page: number;
    bbox: [number, number, number, number] | null;
    method: string;
    reliability: number | null;
  }[];
  validation_status?: 'review';
}

export interface EobServiceTable {
  columns: { id: string; label: string }[];
  rows: Record<string, EobEntry[]>[];
}

export interface EraIssue {
  code: string;
  segment?: number;
  page?: number;
  message: string;
}

export interface EobFinancialCheck {
  rule: string;
  status: 'passed' | 'failed' | 'incomplete';
  actual: string | null;
  expected: string | null;
  discrepancy: string | null;
  severity: 'critical' | 'warning' | 'info';
  requires_review: boolean;
}

export interface EobClaim {
  number: number;
  status_code: string;
  status_label: string;
  outcome: 'passed' | 'needs_review';
  issues: EraIssue[];
  currency: { code: string | null; source: string | null } | null;
  service_table: EobServiceTable | null;
  financial_validation?: EobFinancialCheck[];
  fields: {
    id: string;
    label: string;
    section: 'claim' | 'payments' | 'services';
    hidden: boolean;
    missing_reason?: 'unreadable' | 'not_reported' | 'not_located_or_unreadable';
    entries: EobEntry[];
  }[];
}

export interface EobDraft {
  outcome: 'passed' | 'needs_review' | 'invalid';
  issues: EraIssue[];
  claims: EobClaim[];
  instructions_need_review: boolean;
  can_download: boolean;
  download_masks_identifiers: boolean;
  download_masking_requirement?: 'server_policy' | 'export_permissions' | null;
  source_kind?: 'scan';
  draft_id?: string | null;
  can_finalize?: boolean;
}

// Field Result
export interface FieldResult {
  value: unknown;
  confidence: number;
  confidence_level: ConfidenceLevel;
  location?: string;
  passes_agree: boolean;
  validation_passed: boolean;
}

// Validation Result
export interface ValidationResult {
  is_valid: boolean;
  field_validations: Record<string, unknown>;
  cross_field_validations: unknown[];
  hallucination_flags: string[];
  warnings: string[];
  errors: string[];
}

// Processing Metadata
export interface ProcessingMetadata {
  document_type?: string;
  processing_time_ms: number;
  vlm_calls: number;
  retries: number;
  pages_processed: number;
  fields_extracted: number;
  validation_checks: number;
}

// Process Request
export interface ProcessRequest {
  pdf_path: string;
  schema_name?: string;
  export_format?: ExportFormat;
  output_dir?: string;
  mask_phi?: boolean;
  priority?: ProcessingPriority;
  extraction_mode?: ExtractionMode;
  async_processing?: boolean;
  callback_url?: string;
}

// Process Response
export interface ProcessResponse {
  processing_id: string;
  status: TaskStatus;
  data: Record<string, unknown>;
  field_metadata: Record<string, FieldResult>;
  validation?: ValidationResult;
  metadata?: ProcessingMetadata;
  overall_confidence: number;
  confidence_level: ConfidenceLevel;
  requires_human_review: boolean;
  human_review_reason?: string;
  output_path?: string;
  document_name?: string | null;
  records?: Array<{
    record_id: number;
    page_number: number;
    fields: Record<string, unknown>;
    confidence?: number;
  }>;
  can_reprocess?: boolean;
  phi_protected?: boolean;
  errors: string[];
  warnings: string[];
}

// Async Process Response
export interface AsyncProcessResponse {
  task_id: string;
  status: TaskStatus;
  message: string;
  status_url: string;
}

// Batch Request
export interface BatchProcessRequest {
  pdf_paths: string[];
  schema_name?: string;
  export_format?: ExportFormat;
  output_dir: string;
  mask_phi?: boolean;
  stop_on_error?: boolean;
  async_processing?: boolean;
}

// Batch Item Result
export interface BatchItemResult {
  pdf_path: string;
  processing_id: string;
  status: TaskStatus;
  output_path?: string;
  error?: string;
}

// Batch Response
export interface BatchProcessResponse {
  batch_id: string;
  status: TaskStatus;
  total_documents: number;
  successful: number;
  failed: number;
  started_at: string;
  completed_at?: string;
  duration_ms?: number;
  results: BatchItemResult[];
}

// Task Status Response
export interface TaskStatusResponse {
  task_id: string;
  status: TaskStatus;
  ready: boolean;
  successful?: boolean;
  document_name?: string | null;
  submitted_at?: string | null;
  processing_id?: string | null;
  progress?: {
    current: number;
    total: number;
    stage: string;
  };
  result?: ProcessResponse | BatchProcessResponse;
  error?: string;
}

// Async Process Response
export interface AsyncProcessResponse {
  task_id: string;
  status: TaskStatus;
  message: string;
  status_url: string;
}

// Preview Request
export interface PreviewRequest {
  processing_id: string;
  style?: PreviewStyle;
  include_confidence?: boolean;
  include_validation?: boolean;
  mask_phi?: boolean;
}

// Preview Response
export interface PreviewResponse {
  processing_id: string;
  format: string;
  content: string;
  generated_at: string;
}

// Health Response
export interface HealthResponse {
  status: 'healthy' | 'degraded';
  version: string;
  timestamp: string;
  components: Record<string, ComponentHealth>;
}

export interface ComponentHealth {
  status?: 'healthy' | 'degraded' | 'unhealthy' | 'disabled' | 'not_configured' | 'unknown';
  latency_ms?: number;
  error?: string;
  message?: string;
  [key: string]: unknown;
}

// Schema Info
export interface SchemaInfo {
  name: string;
  description: string;
  document_type: string;
  field_count: number;
  version: string;
}

export interface SchemaField {
  name: string;
  type: string;
  required: boolean;
  description?: string;
  validation_rules?: string[];
}

// Worker Status
export interface WorkerStatus {
  name: string;
  status: 'online' | 'offline';
  active_tasks: number;
  processed: number;
  failed: number;
}

// Queue Stats
export interface QueueStats {
  name: string;
  pending: number;
  active: number;
  completed: number;
  reserved: number;
  scheduled: number;
}

// Error Response
export interface ErrorResponse {
  error: string;
  message: string;
  details?: Record<string, unknown>;
  timestamp: string;
}

// Auth Types
export interface LoginRequest {
  username: string;
  password: string;
}

export interface LoginResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
}

export interface User {
  user_id: string;
  username: string;
  email: string;
  roles: string[];
  permissions: string[];
}

// Dashboard Metrics
export interface DashboardMetrics {
  completed_tasks_today: number | null;
  active_tasks: number | null;
  pending_tasks: number | null;
  failed_tasks_today: number | null;
}

// Recent Activity
export interface RecentActivity {
  id: string;
  type: 'process' | 'export' | 'review' | 'error';
  description: string;
  timestamp: string;
  status: TaskStatus;
  document_name?: string | null;
}

// ─── Multi-Record Types ───

export interface MultiRecordItem {
  record_id: number;
  page_number: number;
  primary_identifier: string;
  entity_type: string;
  fields: Record<string, unknown>;
  confidence: number;
  extraction_time_ms: number;
}

export interface MultiRecordDuplicate {
  primary_identifier: string;
  occurrences: number;
  pages: number[];
  record_ids: number[];
}

export interface MultiRecordResponse {
  pdf_path: string;
  document_type: string;
  entity_type: string;
  total_pages: number;
  total_records: number;
  unique_records: number;
  schema_fields: Array<{
    field_name: string;
    display_name: string;
    field_type: string;
    description: string;
    required: boolean;
  }>;
  records: MultiRecordItem[];
  duplicates: MultiRecordDuplicate[];
  total_vlm_calls: number;
  processing_time_ms: number;
  output_paths: Record<string, string>;
}
