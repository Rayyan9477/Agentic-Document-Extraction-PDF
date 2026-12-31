import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { ReactNode } from 'react';
import { describe, expect, it, vi } from 'vitest';
import EraEobPage from '@/app/era-eob/page';
import { ClaimReview, groupClaims } from '@/app/era-eob/ClaimReview';
import { eraEobApi } from '@/lib/api';
import type { EobClaim } from '@/types/api';

vi.mock('@/components/layout', () => ({ AppLayout: ({ children }: { children: ReactNode }) => <>{children}</> }));
vi.mock('@/store/authStore', () => ({ useAuthStore: () => 'viewer-id' }));
vi.mock('@/lib/api', async (importOriginal) => {
  const api = await importOriginal<typeof import('@/lib/api')>();
  return { ...api, eraEobApi: { options: vi.fn(), interpret: vi.fn(), generate: vi.fn(), download: vi.fn() } };
});

function claim(number: number, outcome: EobClaim['outcome'], statusCode: string): EobClaim {
  return {
    number, outcome, status_code: statusCode, status_label: statusCode === '4' ? 'Denied' : 'Processed as primary',
    currency: null, issues: [], service_table: null,
    fields: [{ id: 'paid', label: 'Plan paid', section: 'payments', hidden: false, entries: [{ value: '$0.00', source: 'CLP04@5' }] }],
  };
}

describe('ERA draft review', () => {
  it('filters the claim list and reports explicit row selections', () => {
    const onSelect = vi.fn();
    const onFilterChange = vi.fn();
    const groups = groupClaims([claim(1, 'passed', '1'), claim(2, 'needs_review', '4')]);
    const { rerender } = render(<ClaimReview groups={groups} filter="all" selected={1} onFilterChange={onFilterChange} onSelect={onSelect} />);
    expect(screen.getByRole('button', { name: 'Claim 1' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Needs review (1)' }));
    expect(onFilterChange).toHaveBeenCalledWith('review');
    rerender(<ClaimReview groups={groups} filter="review" selected={2} onFilterChange={onFilterChange} onSelect={onSelect} />);
    expect(screen.queryByRole('button', { name: 'Claim 1' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Claim 2' }));
    expect(onSelect).toHaveBeenCalledWith(2);
    expect(screen.getByText('$0.00')).toBeInTheDocument();
  });

  it('submits reviewed fields and hides the draft when the claim filter is empty', async () => {
    vi.mocked(eraEobApi.options).mockResolvedValue({
      presets: [{ id: 'standard', label: 'Standard draft', fields: ['paid'] }],
      fields: [{ id: 'paid', label: 'Plan paid' }, { id: 'charges', label: 'Provider charges' }],
      code_references: { adjustments: 'https://x12.org/codes/claim-adjustment-reason-codes', remarks: 'https://x12.org/codes/remittance-advice-remark-codes' },
    });
    vi.mocked(eraEobApi.interpret).mockResolvedValue({ fields: ['paid'], unresolved: ['appeal deadline'] });
    vi.mocked(eraEobApi.generate).mockResolvedValue({
      claims: [claim(1, 'passed', '1')], outcome: 'passed', issues: [], instructions_need_review: false,
      can_download: true, download_masks_identifiers: true, download_masking_requirement: 'export_permissions',
    });
    render(<QueryClientProvider client={new QueryClient()}><EraEobPage /></QueryClientProvider>);
    await screen.findByLabelText('Layout');
    fireEvent.change(screen.getByLabelText('Draft setup'), { target: { value: 'instructions' } });
    await userEvent.upload(screen.getByLabelText('ERA file'), new File(['835'], 'example.835'));
    fireEvent.change(screen.getByLabelText('Instructions'), { target: { value: 'Show plan paid and appeal deadline.' } });
    expect(screen.getByRole('button', { name: 'Generate draft' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Review field selection' }));
    expect(await screen.findByText('appeal deadline')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Provider charges' }));
    const generate = screen.getByRole<HTMLButtonElement>('button', { name: 'Generate draft' });
    expect(generate).toBeEnabled();
    fireEvent.submit(generate.form!);
    await waitFor(() => expect(eraEobApi.generate).toHaveBeenCalledTimes(1));
    const [body] = vi.mocked(eraEobApi.generate).mock.calls[0];
    expect(body.get('mode')).toBe('fields');
    expect(body.getAll('fields')).toEqual(['paid', 'charges']);
    expect(body.has('instructions')).toBe(false);

    expect(await screen.findByRole('button', { name: 'Download PDF' })).toBeInTheDocument();
    const mask = screen.getByRole('switch', { name: 'Mask PHI in downloads' });
    expect(mask).toBeChecked();
    expect(mask).toBeDisabled();
    expect(mask).toHaveAccessibleDescription('Your account needs document export and PHI export permissions to turn off masking.');
    fireEvent.click(screen.getByRole('button', { name: 'Denied (0)' }));
    expect(screen.getByText('No claims match this filter.')).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Explanation of benefits draft' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Download PDF' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Download HTML' })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'All claims (1)' }));
    expect(screen.getByRole('heading', { name: 'Explanation of benefits draft' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Download PDF' })).toBeInTheDocument();
  });

  it.each([
    ['pdf', 'application/pdf'], ['png', 'image/png'], ['jpg', 'image/jpeg'], ['jpeg', 'image/jpeg'],
  ])('accepts %s files and shows vision processing on selection', async (extension, type) => {
    vi.mocked(eraEobApi.options).mockResolvedValue({
      presets: [{ id: 'standard', label: 'Standard draft', fields: ['paid'] }],
      fields: [{ id: 'paid', label: 'Plan paid' }],
      code_references: { adjustments: '', remarks: '' },
    });
    render(<QueryClientProvider client={new QueryClient()}><EraEobPage /></QueryClientProvider>);
    await screen.findByLabelText('Layout');
    const longName = `${'source-remittance-'.repeat(9)}.${extension}`;
    const file = new File(['synthetic'], longName, { type });
    await userEvent.upload(screen.getByLabelText('ERA file'), file);
    expect(screen.getByText(longName)).toHaveAttribute('title', longName);
    expect(screen.getByText('Local OCR and claim checks. LM Studio reviews unclear cells.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Generate draft' })).toBeEnabled();
  });

  it.each([
    ['example.835', undefined], ['example.pdf', 'saved-scan'],
  ])('uses the masking selection for %s downloads', async (filename, draftId) => {
    vi.mocked(eraEobApi.options).mockResolvedValue({
      presets: [{ id: 'standard', label: 'Standard draft', fields: ['paid'] }],
      fields: [{ id: 'paid', label: 'Plan paid' }],
      code_references: { adjustments: '', remarks: '' },
    });
    const generateDraft = vi.mocked(eraEobApi.generate).mockClear().mockResolvedValue({
      claims: [claim(1, 'passed', '1')], outcome: 'passed', issues: [], instructions_need_review: false,
      can_download: true, download_masks_identifiers: false, ...(draftId && { source_kind: 'scan' as const, draft_id: draftId }),
    });
    const download = vi.mocked(eraEobApi.download).mockClear().mockResolvedValue(undefined);
    render(<QueryClientProvider client={new QueryClient()}><EraEobPage /></QueryClientProvider>);
    await screen.findByLabelText('Layout');
    await userEvent.upload(screen.getByLabelText('ERA file'), new File(['synthetic'], filename));
    fireEvent.submit(screen.getByRole<HTMLButtonElement>('button', { name: 'Generate draft' }).form!);

    const mask = await screen.findByRole('switch', { name: 'Mask PHI in downloads' });
    const source = draftId ? { draftId } : { body: expect.any(FormData) };
    expect(mask).toBeChecked();
    await userEvent.click(screen.getByRole('button', { name: 'Download PDF' }));
    await waitFor(() => expect(download.mock.lastCall?.[0]).toEqual({ ...source, format: 'pdf', claimNumber: 1, maskPhi: true }));
    await waitFor(() => expect(mask).toBeEnabled());
    await userEvent.click(mask);
    expect(mask).not.toBeChecked();
    await userEvent.click(screen.getByRole('button', { name: 'Download HTML' }));
    await waitFor(() => expect(download.mock.lastCall?.[0]).toEqual({ ...source, format: 'html', claimNumber: 1, maskPhi: false }));
    expect(generateDraft).toHaveBeenCalledTimes(1);
  });
});
