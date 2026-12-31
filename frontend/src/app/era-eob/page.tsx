'use client';

import { useState, type FormEvent } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Download, FileCheck, FileUp, ShieldAlert } from 'lucide-react';
import { AppLayout } from '@/components/layout';
import { Badge, Button, Card } from '@/components/ui';
import { ApiError, eraEobApi } from '@/lib/api';
import { useAuthStore } from '@/store/authStore';
import type { EobClaim, EobEntry, EobServiceTable } from '@/types/api';
import { ClaimReview, groupClaims, type ClaimFilter } from './ClaimReview';

type Mode = 'preset' | 'fields' | 'instructions';
const scanExtension = /\.(pdf|png|jpe?g|webp|tiff?)$/i;
const scanMimeTypes = ['application/pdf', 'image/png', 'image/jpeg', 'image/webp', 'image/tiff'];
const acceptedFiles = [
  '.835', '.era', '.edi', '.x12', '.txt', '.pdf', '.png', '.jpg', '.jpeg', '.webp', '.tiff', '.tif', ...scanMimeTypes,
].join(',');

function missingValue(hidden: boolean) {
  return hidden ? 'Hidden by privacy settings' : 'Field not found in the ERA';
}

function Entries({ entries, hidden = false, unreadable = false }: { entries: EobEntry[]; hidden?: boolean; unreadable?: boolean }) {
  if (!entries.length) return <p className="text-surface-600">{unreadable ? 'Unreadable in scan' : missingValue(hidden)}</p>;
  return (
    <div className="space-y-2">
      {entries.map(({ value, source, explanation, origin }, index) => (
        <div key={`${source}-${index}`}>
          <p>{value}</p>
          {explanation && <p className="mt-0.5 text-xs text-surface-700">{explanation}</p>}
          {origin === 'calculated' && <p className="text-xs text-surface-600">Calculated from source amounts</p>}
          {origin === 'recovered' && <p className="text-xs text-surface-600">Recovered from source region</p>}
          {source && <p className="text-xs text-surface-600">{source}</p>}
        </div>
      ))}
    </div>
  );
}

function DraftFields({ fields }: { fields: EobClaim['fields'] }) {
  return (
    <dl className="divide-y divide-surface-200 border-y border-surface-200">
      {fields.map((field) => (
        <div key={field.id} className="grid gap-1 py-3 text-sm sm:grid-cols-[minmax(9rem,1fr)_2fr] sm:gap-4">
          <dt className="font-medium text-surface-900">{field.label}</dt>
          <dd className="min-w-0 space-y-2 break-words text-surface-700">
            <Entries entries={field.entries} hidden={field.hidden} unreadable={field.missing_reason === 'unreadable'} />
          </dd>
        </div>
      ))}
    </dl>
  );
}

function ServiceLines({ table }: { table: EobServiceTable }) {
  return (
    <section aria-labelledby="service-lines" className="space-y-2">
      <h3 id="service-lines" className="font-semibold text-surface-900">Service lines</h3>
      <div className="overflow-x-auto rounded-lg border border-surface-200">
        <table className="min-w-full text-left text-sm text-surface-700">
          <thead className="bg-surface-100 text-surface-900">
            <tr>{table.columns.map(({ id, label }) => <th key={id} scope="col" className="px-3 py-2">{label}</th>)}</tr>
          </thead>
          <tbody className="divide-y divide-surface-200">
            {table.rows.map((row, index) => (
              <tr key={index} className="even:bg-surface-50">
                {table.columns.map(({ id }) => (
                  <td key={id} className="min-w-16 break-words px-3 py-2 align-top tabular-nums">
                    <Entries entries={row[id] ?? []} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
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
  const [claimNumber, setClaimNumber] = useState(1);
  const [claimFilter, setClaimFilter] = useState<ClaimFilter>('all');
  const [maskDownloadPhi, setMaskDownloadPhi] = useState(true);

  const options = useQuery({
    queryKey: ['era-eob', 'options', userId], queryFn: eraEobApi.options,
    enabled: !!userId, retry: (attempts, error) => !(error instanceof ApiError && error.status === 401) && attempts < 2,
  });
  const draft = useMutation({ mutationFn: eraEobApi.generate, onSuccess: () => {
    setClaimFilter('all');
    setClaimNumber(1);
    setMaskDownloadPhi(true);
  } });
  const downloadDraft = useMutation({ mutationFn: eraEobApi.download });
  const interpretation = useMutation({
    mutationFn: eraEobApi.interpret,
    onMutate: () => { draft.reset(); downloadDraft.reset(); },
    onSuccess: (result) => setFields(result.fields),
  });
  const report = draft.data;
  const isScan = file && (scanExtension.test(file.name) || scanMimeTypes.includes(file.type));
  const claimGroups = groupClaims(report?.claims ?? []);
  const matchingClaims = claimGroups[claimFilter];
  const claim = matchingClaims.find((item) => item.number === claimNumber) ?? matchingClaims[0];
  const patientDetails = claim?.fields.filter((field) => field.section === 'claim' && (
    field.id !== 'service_dates' || field.entries.length > 0 || !claim.service_table
  )) ?? [];
  const otherFields = claim?.fields.filter((field) => field.section !== 'claim' && (!claim.service_table || (
    field.id !== 'service_lines' && (
      field.entries.length > 0 || (
        !['allowed_amount', 'adjustments'].includes(field.id)
        && !(field.id === 'remarks' && claim.service_table.columns.some(({ id }) => id === 'remarks'))
      )
    )
  ))) ?? [];
  const missingFields = [...patientDetails, ...otherFields].filter((field) => !field.hidden && !field.entries.length).length;
  const issues = [...(report?.issues ?? []), ...(claim?.issues ?? [])];
  const needsReview = !!report && (
    report.issues.length > 0 || claim?.outcome === 'needs_review' || report.instructions_need_review
  );

  function draftForm(sourceFile: File) {
    const body = new FormData();
    body.set('file', sourceFile);
    body.set('mode', mode === 'instructions' ? 'fields' : mode);
    if (mode === 'preset') body.set('preset', preset);
    else fields.forEach((field) => body.append('fields', field));
    return body;
  }

  function generate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (file && (mode !== 'instructions' || interpretation.isSuccess)) draft.mutate(draftForm(file));
  }

  function downloadClaim(format: 'pdf' | 'html') {
    if (!file || !claim || !report) return;
    const options = { format, claimNumber: claim.number, maskPhi: maskDownloadPhi || report.download_masks_identifiers };
    if (report.source_kind === 'scan') {
      if (report.draft_id) downloadDraft.mutate({ ...options, draftId: report.draft_id });
    } else {
      downloadDraft.mutate({ ...options, body: draftForm(file) });
    }
  }

  const inputClass = 'block w-full min-w-0 max-w-full rounded-lg border border-surface-300 bg-white p-2.5 text-sm text-surface-900';

  return (
    <AppLayout>
      <div className="mx-auto max-w-6xl space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">ERA to EOB</h1>
          <p className="mt-1 text-sm text-surface-700">Create a claim-by-claim explanation of benefits draft from an X12 835, remittance PDF, or photo.</p>
        </div>

        <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-[22rem_minmax(0,1fr)]">
          <Card variant="elevated" padding="none" className="min-w-0 p-4 sm:p-8">
            <form onSubmit={generate} onChange={() => { draft.reset(); downloadDraft.reset(); }}>
              <fieldset disabled={draft.isPending || downloadDraft.isPending || interpretation.isPending} className="min-w-0 space-y-5">
                <div className="space-y-2">
                  <p id="era-file-label" className="text-sm font-semibold text-surface-900">ERA file</p>
                  <input id="era-file" type="file" accept={acceptedFiles} required className="peer sr-only"
                    aria-labelledby="era-file-label" aria-describedby="era-file-help"
                    onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
                  <label htmlFor="era-file"
                    className="flex min-w-0 cursor-pointer items-center gap-3 rounded-xl border border-surface-300 bg-surface-50 p-3 transition-colors hover:border-primary-400 hover:bg-primary-50 peer-focus-visible:ring-2 peer-focus-visible:ring-primary-500 peer-disabled:cursor-not-allowed peer-disabled:opacity-60">
                    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-primary-100 text-primary-800" aria-hidden="true">
                      <FileUp className="h-5 w-5" />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block text-sm font-semibold text-primary-800">{file ? 'Change file' : 'Choose file'}</span>
                      <span className="block truncate text-xs text-surface-600" title={file?.name}>{file?.name ?? 'No file selected'}</span>
                    </span>
                  </label>
                  <p id="era-file-help" className="text-xs text-surface-600">835 up to 2 MB. PDF, PNG, JPEG, WebP, or TIFF up to 20 MB and 12 pages.</p>
                  {file && <p className="text-xs text-surface-700" role="status">{isScan ? 'Local OCR and claim checks. LM Studio reviews unclear cells.' : 'X12 835 claim checks'}</p>}
                </div>

                <div className="space-y-2">
                  <label className="block text-sm font-semibold text-surface-900" htmlFor="eob-mode">Draft setup</label>
                  <select id="eob-mode" className={`${inputClass} truncate`} value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
                    <option value="preset">Use a preset</option>
                    <option value="fields">Choose common fields</option>
                    <option value="instructions">Describe what to include</option>
                  </select>
                </div>

                {mode === 'preset' && options.data && (
                  <div className="space-y-2">
                    <label className="block text-sm font-semibold text-surface-900" htmlFor="eob-preset">Layout</label>
                    <select id="eob-preset" className={`${inputClass} truncate`} value={preset} onChange={(event) => setPreset(event.target.value)}>
                      {options.data.presets.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
                    </select>
                    {preset === 'standard' && <p className="text-xs text-surface-600">Based on the fields in the CMS sample EOB.</p>}
                  </div>
                )}

                {mode === 'instructions' && (
                  <div className="space-y-2">
                    <label className="block text-sm font-semibold text-surface-900" htmlFor="eob-instructions">Instructions</label>
                    <textarea id="eob-instructions" maxLength={1200} rows={4} className={inputClass} required
                      placeholder="Show the deductible, plan paid, and what the patient owes. Leave out the patient name."
                      value={instructions} onChange={(event) => { setInstructions(event.target.value); interpretation.reset(); }} />
                    <p className="text-xs text-surface-600">Describe which fields to include or omit.</p>
                    <Button type="button" variant="secondary" size="sm" loading={interpretation.isPending}
                      disabled={!instructions.trim()} onClick={() => interpretation.mutate(instructions.trim())}>
                      Review field selection
                    </Button>
                    {interpretation.error && <p role="alert" className="text-sm text-error-700">{requestError(interpretation.error)}</p>}
                    {!!interpretation.data?.unresolved.length && (
                      <div role="status" className="rounded-lg bg-warning-50 p-3 text-sm text-warning-800">
                        <p className="font-semibold">Could not fully apply</p>
                        <ul className="list-disc space-y-1 break-words pl-5">
                          {interpretation.data.unresolved.map((part, index) => <li key={index}>{part}</li>)}
                        </ul>
                      </div>
                    )}
                  </div>
                )}

                {options.data && (mode === 'fields' || (mode === 'instructions' && interpretation.isSuccess)) && (
                  <fieldset className="min-w-0 space-y-2">
                    <legend className="text-sm font-semibold text-surface-900">
                      {mode === 'instructions' ? 'Confirm or edit fields' : 'Include fields'}
                    </legend>
                    {options.data.fields.map(({ id, label }) => (
                      <label key={id} className="flex items-center gap-2 text-sm text-surface-700">
                        <input type="checkbox" checked={fields.includes(id)} onChange={(event) => {
                          const checked = event.target.checked;
                          setFields((current) => checked ? [...current, id] : current.filter((field) => field !== id));
                        }} />
                        {label}
                      </label>
                    ))}
                  </fieldset>
                )}

                {options.error && <p role="alert" className="text-sm text-error-700">{requestError(options.error)}</p>}
                {draft.error && <p role="alert" className="text-sm text-error-700">{requestError(draft.error)}</p>}
                <Button type="submit" className="w-full" loading={draft.isPending}
                  disabled={!file || !options.data || (mode !== 'preset' && !fields.length) || (mode === 'instructions' && !interpretation.isSuccess)}>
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
                <p className="text-sm text-surface-600" role="status">{draft.isPending
                  ? (isScan ? 'Reading the scan and checking claim amounts. Each page may take a few minutes.' : 'Checking the 835 and preparing the draft…')
                  : 'Upload an ERA or scan and generate a draft to review the claims.'}</p>
              </div>
            ) : (
              <div className="space-y-5">
                {!!report.claims.length && (
                  <ClaimReview groups={claimGroups} filter={claimFilter} selected={claim?.number} onFilterChange={setClaimFilter} onSelect={setClaimNumber} />
                )}
                {(claim || !report.claims.length) && <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-xl font-semibold text-surface-900">{claim ? 'Explanation of benefits draft' : 'Draft unavailable'}</h2>
                    {claim && <p className="mt-1 text-sm font-semibold text-surface-900">Claim {claim.number}</p>}
                    {claim && <p className="mt-1 text-sm text-surface-600">Draft only. Not a bill.</p>}
                    {claim && report.can_download && report.download_masks_identifiers && (
                      <p id="eob-masking-required" className="mt-1 text-sm text-surface-600">
                        {report.download_masking_requirement === 'export_permissions'
                          ? 'Your account needs document export and PHI export permissions to turn off masking.'
                          : 'Server privacy settings require masking in downloads.'}
                      </p>
                    )}
                    {claim && report.source_kind === 'scan' && !report.can_download && (
                      <p role="status" className="mt-1 text-sm text-surface-600">Scan downloads are temporarily unavailable.</p>
                    )}
                  </div>
                  {claim && report.can_download && (
                    <div className="space-y-2">
                      <label className="flex items-center gap-2 text-sm text-surface-700">
                        <input type="checkbox" role="switch" className="h-4 w-4 accent-primary-700"
                          checked={maskDownloadPhi || report.download_masks_identifiers}
                          disabled={report.download_masks_identifiers || downloadDraft.isPending}
                          aria-describedby={report.download_masks_identifiers ? 'eob-masking-required' : undefined}
                          onChange={(event) => setMaskDownloadPhi(event.target.checked)} />
                        Mask PHI in downloads
                      </label>
                      <div className="flex flex-wrap gap-2">
                        <Button size="sm" variant="primary" leftIcon={<Download className="h-4 w-4" />}
                          disabled={downloadDraft.isPending} onClick={() => downloadClaim('pdf')}>Download PDF</Button>
                        <Button size="sm" variant="secondary" disabled={downloadDraft.isPending}
                          onClick={() => downloadClaim('html')}>Download HTML</Button>
                      </div>
                    </div>
                  )}
                </div>}
                {claim && downloadDraft.error && <p role="alert" className="text-sm text-error-700">{requestError(downloadDraft.error)}</p>}

                {claim && (
                  <>
                    <div className="flex flex-wrap items-center justify-between gap-3">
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

                {(needsReview || report.outcome === 'invalid' || issues.length > 0 || !report.claims.length) && (
                  <div className="rounded-lg border border-warning-200 bg-warning-50 p-3 text-sm text-warning-800">
                    <p className="flex items-center gap-2 font-semibold"><ShieldAlert className="h-4 w-4" />
                      {report.outcome === 'invalid' ? (report.source_kind === 'scan' ? 'Could not create a draft from this scan' : 'The ERA failed validation') : 'Review needed'}
                    </p>
                    {report.instructions_need_review && (
                      <p className="mt-1">Some requested fields or instructions could not be applied. The draft shows only the fields that were checked.</p>
                    )}
                    {!report.claims.length && report.outcome !== 'invalid' && <p className="mt-1">The ERA contains no claims to render.</p>}
                    {issues.length > 0 && <ul className="mt-1 list-disc space-y-1 pl-5">
                      {issues.map((issue, index) => <li key={`${issue.code}-${issue.page ?? issue.segment}-${index}`}>{issue.message}</li>)}
                    </ul>}
                  </div>
                )}

                {claim && (
                  <>
                    {claim.financial_validation?.some((check) => check.requires_review) && (
                      <details className="rounded-lg border border-surface-200 p-3 text-sm text-surface-800">
                        <summary className="cursor-pointer font-medium">Financial checks requiring review</summary>
                        <ul className="mt-2 space-y-1">
                          {claim.financial_validation.filter((check) => check.requires_review).map((check, index) => (
                            <li key={`${check.rule}-${index}`}>
                              <span className="capitalize">{check.rule.replaceAll('_', ' ')}</span>
                              {check.status === 'failed'
                                ? ` · Reported ${check.actual}, expected ${check.expected}, difference ${check.discrepancy}`
                                : ' · Insufficient source evidence'}
                            </li>
                          ))}
                        </ul>
                      </details>
                    )}
                    {missingFields > 0 && (
                      <p className="text-sm text-surface-600">
                        {missingFields} selected {missingFields === 1 ? 'field was' : 'fields were'} not found in this claim’s ERA data.
                      </p>
                    )}
                    {otherFields.some((field) => field.section === 'payments') && (
                      <DraftFields fields={otherFields.filter((field) => field.section === 'payments')} />
                    )}
                    {claim.service_table && <ServiceLines table={claim.service_table} />}
                    {otherFields.some((field) => field.section === 'services') && (
                      <DraftFields fields={otherFields.filter((field) => field.section === 'services')} />
                    )}
                    {options.data?.code_references && claim.fields.some(({ id }) => id === 'adjustments' || id === 'remarks') && (
                      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
                        <a className="text-primary-800 underline" href={options.data.code_references.adjustments} target="_blank" rel="noreferrer">X12 adjustment codes</a>
                        <a className="text-primary-800 underline" href={options.data.code_references.remarks} target="_blank" rel="noreferrer">X12 remark codes</a>
                      </div>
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
