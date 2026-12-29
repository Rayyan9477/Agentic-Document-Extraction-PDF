import { Progress } from '@/components/ui';
import type { TaskStatus, TaskStatusResponse } from '@/types/api';

const stageLabels: Partial<Record<TaskStatus, string>> = {
  started: 'Preparing document',
  processing: 'Extracting data',
  validating: 'Validating extraction',
  exporting: 'Saving results',
  cancelling: 'Cancelling task',
};

export function TaskProgress({ task }: { task: TaskStatusResponse }) {
  const stage = stageLabels[task.status];
  if (!stage || task.ready) return null;

  const progress = task.status === 'processing' ? task.progress : undefined;
  const measured = progress && progress.total > 0 ? progress : undefined;

  return (
    <div className="mt-3">
      <Progress label={progress?.stage || stage} value={measured?.current} max={measured?.total} size="sm" />
      {measured && (
        <p className="mt-1 text-xs text-surface-500">
          {measured.current} of {measured.total} documents processed
        </p>
      )}
    </div>
  );
}
