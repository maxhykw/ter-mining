import { useEffect, useState } from 'react';
import { History, ChevronRight, Loader2 } from 'lucide-react';
import { listJobs } from '../api/client';
import type { JobSummary, JobStatus } from '../types/api';

interface Props {
  onSelect: (jobId: string, mode: 'fim' | 'huim') => void;
  activeJobId: string | null;
  refreshTrigger: number;
}

const STATUS_DOT: Record<JobStatus, string> = {
  pending: 'bg-slate-300',
  running: 'bg-indigo-400 animate-pulse',
  done: 'bg-green-400',
  error: 'bg-red-400',
};

export default function JobHistory({ onSelect, activeJobId, refreshTrigger }: Props) {
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setLoading(true);
    listJobs()
      .then(setJobs)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [refreshTrigger]);

  if (jobs.length === 0 && !loading) return null;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
      <div className="flex items-center gap-2 mb-4 text-sm font-semibold text-slate-700">
        <History size={15} />
        Job History
        {loading && <Loader2 size={13} className="animate-spin text-slate-400 ml-1" />}
      </div>

      <ul className="space-y-2">
        {jobs.map((job) => (
          <li key={job.job_id}>
            <button
              onClick={() => onSelect(job.job_id, job.mode)}
              className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-sm transition-colors ${
                activeJobId === job.job_id
                  ? 'bg-indigo-50 border border-indigo-200 text-indigo-700'
                  : 'hover:bg-slate-50 text-slate-600'
              }`}
            >
              <div className="flex items-center gap-2 min-w-0">
                <span className={`w-2 h-2 rounded-full flex-shrink-0 ${STATUS_DOT[job.status]}`} />
                <div className="min-w-0">
                  {job.name && (
                    <div className="text-xs font-semibold text-slate-700 truncate">{job.name}</div>
                  )}
                  <div className="font-mono text-xs text-slate-400">{job.job_id}</div>
                  <div className="text-[10px] uppercase tracking-wide text-slate-400">{job.mode}</div>
                </div>
              </div>
              <div className="flex items-center gap-1 text-xs text-slate-400">
                {Math.round(job.progress * 100)}%
                <ChevronRight size={13} />
              </div>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
