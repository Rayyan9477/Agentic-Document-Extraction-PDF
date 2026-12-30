'use client';

import { Badge, Button } from '@/components/ui';
import type { EobClaim } from '@/types/api';

const filters = [
  { id: 'all', label: 'All claims' },
  { id: 'review', label: 'Needs review' },
  { id: 'denied', label: 'Denied' },
] as const;

export type ClaimFilter = (typeof filters)[number]['id'];

export function groupClaims(claims: EobClaim[]): Record<ClaimFilter, EobClaim[]> {
  return {
    all: claims,
    review: claims.filter((claim) => claim.outcome === 'needs_review'),
    denied: claims.filter((claim) => claim.status_code === '4'),
  };
}

function fieldValue(claim: EobClaim, fieldId: string) {
  const field = claim.fields.find(({ id }) => id === fieldId);
  return field?.entries[0]?.value;
}

export function ClaimReview({ groups, filter, selected, onFilterChange, onSelect }: {
  groups: Record<ClaimFilter, EobClaim[]>;
  filter: ClaimFilter;
  selected?: number;
  onFilterChange: (filter: ClaimFilter) => void;
  onSelect: (claimNumber: number) => void;
}) {
  const claims = groups.all;
  const matchingClaims = groups[filter];
  const columns = [{ id: 'paid', label: 'Plan paid' }, { id: 'patient_share', label: 'Patient responsibility' }]
    .filter(({ id }) => claims[0]?.fields.some((field) => field.id === id));

  return (
    <section aria-labelledby="claim-review" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="claim-review" className="font-semibold text-surface-900">Claim review</h3>
        <span className="text-sm text-surface-600">{claims.length} {claims.length === 1 ? 'claim' : 'claims'}</span>
      </div>
      <div className="flex flex-wrap gap-2" aria-label="Filter claims" role="group">
        {filters.map(({ id, label }) => (
          <Button key={id} type="button" size="sm" variant={id === filter ? 'primary' : 'secondary'}
            aria-pressed={id === filter} onClick={() => onFilterChange(id)}>
            {label} ({groups[id].length})
          </Button>
        ))}
      </div>
      {matchingClaims.length ? (
        <div className="max-h-72 overflow-auto rounded-lg border border-surface-200">
          <table className="w-full text-sm text-surface-700">
            <thead className="sticky top-0 bg-surface-100 text-left text-surface-900">
              <tr>
                <th scope="col" className="px-3 py-2">Claim</th>
                <th scope="col" className="px-3 py-2">Claim status</th>
                {columns.map(({ id, label }) => <th key={id} scope="col" className="px-3 py-2">{label}</th>)}
                <th scope="col" className="px-3 py-2">ERA checks</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-surface-200">
              {matchingClaims.map((claim) => {
                const reference = fieldValue(claim, 'reference');
                const review = claim.outcome === 'needs_review';
                return (
                  <tr key={claim.number} className={claim.number === selected ? 'bg-primary-50' : undefined}>
                    <th scope="row" className="px-3 py-2 text-left">
                      <button type="button" aria-pressed={claim.number === selected} onClick={() => onSelect(claim.number)}
                        className="block break-words font-semibold text-primary-800 hover:underline">
                        Claim {claim.number}
                      </button>
                      {reference && <span className="block break-all text-xs font-normal text-surface-600">{reference}</span>}
                    </th>
                    <td className="px-3 py-2">{claim.status_label}</td>
                    {columns.map(({ id }) => <td key={id} className="px-3 py-2 tabular-nums">{fieldValue(claim, id) ?? 'Field not found'}</td>)}
                    <td className="px-3 py-2"><Badge variant={review ? 'warning' : 'success'}>{review ? 'Needs review' : 'Passed'}</Badge></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : <p role="status" className="text-sm text-surface-600">No claims match this filter.</p>}
    </section>
  );
}
