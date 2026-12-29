import { apiUrl, requestJson } from '@/lib/api';

export { ApiError } from '@/lib/api';

export interface NormalisedBbox {
  page: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ProvenanceStage {
  stage: string;
  agent?: string;
  confidence?: number;
  reason?: string;
  timestamp?: string;
}

export interface FieldProvenance {
  field_name: string;
  page: number;
  bbox: NormalisedBbox | null;
  confidence: number;
  extraction_path: string[];
  agent_signatures: string[];
  source_block_id: string | null;
  vlm_model_id: string | null;
  mem0_match: string | null;
  stages?: ProvenanceStage[];
}

export interface DocumentProvenanceResponse {
  processing_id: string;
  engine: string;
  field_count: number;
  fields: Record<string, FieldProvenance>;
}

type ProvenancePayload = Omit<DocumentProvenanceResponse, 'fields'> & {
  fields: Record<string, Omit<FieldProvenance, 'field_name'>>;
};

export async function fetchProvenance(processingId: string): Promise<DocumentProvenanceResponse> {
  const result = await requestJson<ProvenancePayload>(`/documents/${encodeURIComponent(processingId)}/provenance`);
  const fields = Object.fromEntries(Object.entries(result.fields).map(([name, field]) => [
    name, { ...field, field_name: name },
  ]));
  return { ...result, fields };
}

export function isProvenanceEmpty(result: DocumentProvenanceResponse | undefined): boolean {
  return !result || Object.keys(result.fields).length === 0;
}

export function pageImageUrl(processingId: string, page: number): string {
  return apiUrl(`/documents/${encodeURIComponent(processingId)}/pages/${page}`);
}
