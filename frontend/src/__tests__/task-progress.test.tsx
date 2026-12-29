import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { TaskProgress } from '@/components/documents/TaskProgress';
import type { TaskStatusResponse } from '@/types/api';

const task: TaskStatusResponse = { task_id: 'test-task', status: 'processing', ready: false };

describe('TaskProgress', () => {
  it('shows the current stage without a percentage for an individual file', () => {
    const { rerender } = render(<TaskProgress task={task} />);
    expect(screen.getByRole('progressbar', { name: 'Extracting data' })).not.toHaveAttribute('aria-valuenow');

    rerender(<TaskProgress task={{ ...task, status: 'exporting' }} />);
    expect(screen.getByRole('progressbar', { name: 'Saving results' })).toBeInTheDocument();

    rerender(<TaskProgress task={{ ...task, status: 'completed', ready: true }} />);
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
  });

  it('uses the batch count and switches to an indeterminate bar on cancellation', () => {
    const batch = { ...task, progress: { stage: 'Processing documents', current: 2, total: 5 } };
    const { rerender } = render(<TaskProgress task={batch} />);
    expect(screen.getByRole('progressbar', { name: 'Processing documents' })).toHaveAttribute('aria-valuenow', '40');
    expect(screen.getByText('2 of 5 documents processed')).toBeInTheDocument();

    rerender(<TaskProgress task={{ ...batch, status: 'cancelling' }} />);
    expect(screen.getByRole('progressbar', { name: 'Cancelling task' })).not.toHaveAttribute('aria-valuenow');
  });
});
