'use client';

import { useState, type FormEvent } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Download, FileCheck, ShieldAlert } from 'lucide-react';
import { AppLayout } from '@/components/layout';
import { Badge, Button, Card } from '@/components/ui';
import { ApiError, eraEobApi } from '@/lib/api';
import { useAuthStore } from '@/store/authStore';
import type { EobClaim } from '@/types/api';

type Mode = 'preset' | 'fields' | 'instructions';

function missingValue(hidden: boolean) {
  return hidden ? 'Hidden by privacy settings' : 'Field not found in the ERA';
}

function DraftFields({ fields }: { fields: EobClaim['fields'] }) {
  return (
    <dl className="divide-y divide-surface-200 border-y border-surface-200">
      {fields.map((field) => (
        <div key={field.id} className="grid gap-1 py-3 text-sm sm:grid-cols-[minmax(9rem,1fr)_2fr] sm:gap-4">
          <dt className="font-medium text-surface-900">{field.label}</dt>
          <dd className="min-w-0 space-y-2 break-words text-surface-700">
            {field.entries.length ? field.entries.map(({ value, source }, index) => (
              <div key={`${source}-${index}`}>
                <p>{value}</p>
                <p className="text-xs text-surface-600">{source}</p>
              </div>
            )) : <p className="text-surface-600">{missingValue(field.hidden)}</p>}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function requestError(error: Error) {
  return error instanceof ApiError && error.status === 401
    ? 'Your session has expired. Sign in again to use ERA to EOB.'
    : error.message;
}

export default function EraEobPage() {
  const userId = useAuthStore((state) => state.user?.user_id);
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<Mode>('preset');
  const [preset, setPreset] = useState('standard');
  const [fields, setFields] = useState<string[]>([]);
  const [instructions, setInstructions] = useState('');
  const [claimIndex, setClaimIndex] = useState(0);

  const options = useQuery({
    queryKey: ['era-eob', 'options', userId], queryFn: eraEobApi.options,
    enabled: !!userId, retry: (attempts, error) => !(error instanceof ApiError && error.status === 401) && attempts < 2,
  });
  const draft = useMutation({ mutationFn: eraEobApi.generate, onSuccess: () => setClaimIndex(0) });
  const downloadDraft = useMutation({ mutationFn: eraEobApi.download });
  const report = draft.data;
  const claim = report?.claims[claimIndex];
  const patientDetails = claim?.fields.filter((field) => field.section === 'claim') ?? [];
  const missingFields = claim?.fields.filter((field) => !field.hidden && field.entries.length === 0).length ?? 0;
  const issues = [...(report?.issues ?? []), ...(claim?.issues ?? [])];
  const needsReview = !!report && (
    report.issues.length > 0 || claim?.outcome === 'needs_review' || report.instructions_need_review
  );

  function draftForm(sourceFile: File) {
    const body = new FormData();
    body.set('file', sourceFile);
    body.set('mode', mode);
    if (mode === 'preset') body.set('preset', preset);
    if (mode === 'fields') fields.forEach((field) => body.append('fields', field));
    if (mode === 'instructions') body.set('instructions', instructions.trim());
    return body;
  }

  function generate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (file) draft.mutate(draftForm(file));
  }

  function downloadClaim(format: 'pdf' | 'html') {
    if (file && claim) downloadDraft.mutate({ body: draftForm(file), format, claimNumber: claim.number });
  }

  const inputClass = 'w-full rounded-lg border border-surface-300 bg-white p-2.5 text-sm text-surface-900';

  return (
    <AppLayout>
      <div className="mx-auto max-w-6xl space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">ERA to EOB</h1>
          <p className="mt-1 text-sm text-surface-700">Create a claim-by-claim explanation of benefits draft from an X12 835.</p>
        </div>

        <div className="grid items-start gap-6 lg:grid-cols-[22rem_minmax(0,1fr)]">
          <Card variant="elevated" padding="lg">
            <form onSubmit={generate} onChange={() => { draft.reset(); downloadDraft.reset(); }}>
              <fieldset disabled={draft.isPending || downloadDraft.isPending} className="space-y-5">
                <div className="space-y-2">
                  <label className="block text-sm font-semibold text-surface-900" htmlFor="era-file">ERA file</label>
                  <input id="era-file" type="file" accept=".835,.era,.edi,.x12,.txt" required className={inputClass}
                    onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
                  <p className="text-xs text-surface-600">X12 835, up to 2 MB</p>
                </div>

                <div className="space-y-2">
                  <label className="block text-sm font-semibold text-surface-900" htmlFor="eob-mode">Draft setup</label>
                  <select id="eob-mode" className={inputClass} value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
                    <option value="preset">Use a preset</option>
                    <option value="fields">Choose common fields</option>
                    <option value="instructions">Describe what to include</option>
                  </select>
                </div>

                {mode === 'preset' && options.data && (
                  <div className="space-y-2">
                    <label className="block text-sm font-semibold text-surface-900" htmlFor="eob-preset">Layout</label>
                    <select id="eob-preset" className={inputClass} value={preset} onChange={(event) => setPreset(event.target.value)}>
                      {options.data.presets.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
                    </select>
                    {preset === 'standard' && <p className="text-xs text-surface-600">Based on the fields in the CMS sample EOB.</p>}
                  </div>
                )}

                {mode === 'fields' && options.data && (
                  <fieldset className="space-y-2">
                    <legend className="text-sm font-semibold text-surface-900">Include fields</legend>
                    {options.data.fields.map(({ id, label }) => (
                      <label key={id} className="flex items-center gap-2 text-sm text-surface-700">
                        <input type="checkbox" checked={fields.includes(id)} onChange={(event) => {
                          setFields(event.target.checked ? [...fields, id] : fields.filter((field) => field !== id));
                        }} />
                        {label}
                      </label>
                    ))}
                  </fieldset>
                )}

                {mode === 'instructions' && (
                  <div className="space-y-2">
                    <label className="block text-sm font-semibold text-surface-900" htmlFor="eob-instructions">Instructions</label>
                    <textarea id="eob-instructions" maxLength={1200} rows={4} className={inputClass} required
                      placeholder="Show the deductible, plan paid, and what the patient owes. Leave out the patient name."
                      value={instructions} onChange={(event) => setInstructions(event.target.value)} />
                    <p className="text-xs text-surface-600">Describe which fields to include or omit.</p>
                  </div>
                )}

                {options.error && <p role="alert" className="text-sm text-error-700">{requestError(options.error)}</p>}
                {draft.error && <p role="alert" className="text-sm text-error-700">{requestError(draft.error)}</p>}
                <Button type="submit" className="w-full" loading={draft.isPending}
                  disabled={!file || !options.data || (mode === 'fields' && !fields.length) || (mode === 'instructions' && !instructions.trim())}>
                  Generate draft
                </Button>
              </fieldset>
            </form>
          </Card>

          <Card variant="elevated" padding="lg" className="min-h-56" aria-busy={draft.isPending}>
            {!report ? (
              <div className="flex min-h-48 flex-col items-center justify-center gap-2 text-center">
                <FileCheck className="h-8 w-8 text-primary-700" aria-hidden="true" />
                <h2 className="font-semibold text-surface-900">Draft preview</h2>
                <p className="text-sm text-surface-600">{draft.isPending ? 'Checking the 835 and preparing the draft…' : 'Upload an ERA and generate a draft to review the claims.'}</p>
              </div>
            ) : (
              <div className="space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-xl font-semibold text-surface-900">{claim ? 'Explanation of benefits draft' : 'Draft unavailable'}</h2>
                    {claim && <p className="mt-1 text-sm text-surface-600">Draft only. Not a bill.</p>}
                    {claim && report.download_masks_identifiers && (
                      <p className="mt-1 text-sm text-surface-600">Downloads hide identifying fields.</p>
                    )}
                  </div>
                  {claim && report.can_download && (
                    <div className="flex flex-wrap gap-2">
                      <Button size="sm" variant="primary" leftIcon={<Download className="h-4 w-4" />}
                        disabled={downloadDraft.isPending} onClick={() => downloadClaim('pdf')}>Download PDF</Button>
                      <Button size="sm" variant="secondary" disabled={downloadDraft.isPending}
                        onClick={() => downloadClaim('html')}>Download HTML</Button>
                    </div>
                  )}
                </div>
                {downloadDraft.error && <p role="alert" className="text-sm text-error-700">{requestError(downloadDraft.error)}</p>}

                {claim && (
                  <>
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <label className="flex items-center gap-2 text-sm font-medium text-surface-900">
                        Claim
                        <select value={claimIndex} onChange={(event) => setClaimIndex(Number(event.target.value))} className={inputClass}>
                          {report.claims.map((item, index) => <option key={item.number} value={index}>{item.number} of {report.claims.length}</option>)}
                        </select>
                      </label>
                      {claim.currency && (
                        <p className="text-sm text-surface-600">
                          {claim.currency.code ? `Currency ${claim.currency.code} · ${claim.currency.source}` : 'Currency not confirmed'}
                        </p>
                      )}
                      <Badge variant={needsReview ? 'warning' : 'success'}>{needsReview ? 'Needs review' : 'ERA checks passed'}</Badge>
                    </div>
                    {patientDetails.length > 0 && (
                      <section className="space-y-2">
                        <h3 className="font-semibold text-surface-900">Patient and claim details</h3>
                        <DraftFields fields={patientDetails} />
                      </section>
                    )}
                  </>
                )}

                {(needsReview || report.outcome === 'invalid' || issues.length > 0 || !claim) && (
                  <div className="rounded-lg border border-warning-200 bg-warning-50 p-3 text-sm text-warning-800">
                    <p className="flex items-center gap-2 font-semibold"><ShieldAlert className="h-4 w-4" />
                      {report.outcome === 'invalid' ? 'The ERA failed validation' : 'Review needed'}
                    </p>
                    {report.instructions_need_review && (
                      <p className="mt-1">Some requested fields or instructions could not be applied. The draft shows only the fields that were checked.</p>
                    )}
                    {!claim && report.outcome !== 'invalid' && <p className="mt-1">The ERA contains no claims to render.</p>}
                    {issues.length > 0 && <ul className="mt-1 list-disc space-y-1 pl-5">
                      {issues.map((issue, index) => <li key={`${issue.code}-${issue.segment}-${index}`}>{issue.message}</li>)}
                    </ul>}
                  </div>
                )}

                {claim && (
                  <>
                    {missingFields > 0 && (
                      <p className="text-sm text-surface-600">
                        {missingFields} selected {missingFields === 1 ? 'field was' : 'fields were'} not found in this claim’s ERA data.
                      </p>
                    )}
                    {claim.fields.length > patientDetails.length && (
                      <DraftFields fields={claim.fields.filter((field) => field.section !== 'claim')} />
                    )}
                  </>
                )}
              </div>
            )}
          </Card>
        </div>
      </div>
    </AppLayout>
  );
}
