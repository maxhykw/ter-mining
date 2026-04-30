import { useEffect, useState } from 'react';
import { CheckCircle, XCircle, Loader2, Clock } from 'lucide-react';
import { getJobStatus, openJobStream } from '../api/client';
import type { JobStatusResponse } from '../types/api';
import LogViewer from './LogViewer';
import ResultsPanel from './ResultsPanel';

interface Props {
  jobId: string;
  mode: 'fim' | 'huim';
}

const STATUS_ICON = {
  pending: <Clock size={18} className="text-slate-400" />,
  running: <Loader2 size={18} className="text-indigo-500 animate-spin" />,
  done: <CheckCircle size={18} className="text-green-500" />,
  error: <XCircle size={18} className="text-red-500" />,
};

const STATUS_COLOR = {
  pending: 'text-slate-500',
  running: 'text-indigo-600',
  done: 'text-green-600',
  error: 'text-red-600',
};

export default function JobStatus({ jobId, mode }: Props) {
  const [job, setJob] = useState<JobStatusResponse | null>(null);

  // Initial fetch
  useEffect(() => {
    getJobStatus(jobId).then(setJob).catch(console.error);
  }, [jobId]);

  // SSE stream for live log lines
  useEffect(() => {
    const es = openJobStream(jobId);

    es.onmessage = (e: MessageEvent<string>) => {
      const data: string = e.data;

      if (data.startsWith('[STATUS:')) {
        // Final status arrived — do one last HTTP fetch to get full result
        getJobStatus(jobId).then(setJob).catch(console.error);
        es.close();
        return;
      }

      // Append log line and update progress from polled state
      setJob((prev) => {
        if (!prev) return prev;
        return { ...prev, logs: [...prev.logs, data] };
      });

      // Poll progress separately every time we get a log line
      getJobStatus(jobId)
        .then((fresh) => {
          setJob((prev) =>
            prev ? { ...fresh, logs: fresh.logs } : fresh
          );
        })
        .catch(() => {});
    };

    es.onerror = () => es.close();

    return () => es.close();
  }, [jobId]);

  if (!job) {
    return (
      <div className="flex items-center gap-2 text-slate-500 text-sm py-4">
        <Loader2 size={16} className="animate-spin" /> Loading job…
      </div>
    );
  }

  const progressPct = Math.round(job.progress * 100);
  const resultMode = job.mode ?? mode;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
      {/* Header */}
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          {STATUS_ICON[job.status]}
          <div>
            {job.name && (
              <div className="font-semibold text-sm text-slate-800">{job.name}</div>
            )}
            <span className={`font-medium text-xs ${STATUS_COLOR[job.status]}`}>
              {job.status.charAt(0).toUpperCase() + job.status.slice(1)}
            </span>
          </div>
        </div>
        <span className="text-xs text-slate-400 font-mono">{job.job_id}</span>
      </div>

      {/* Progress bar */}
      {job.status !== 'done' && job.status !== 'error' && (
        <div className="mb-3">
          <div className="flex justify-between text-xs text-slate-500 mb-1">
            <span>
              {progressPct < 10
                ? 'Initializing...'
                : progressPct < 50
                  ? 'Generating patterns (LLM)...'
                  : progressPct < 80
                    ? 'Assembling transactions...'
                    : 'Validating dataset...'}
            </span>
            <span>{progressPct}%</span>
          </div>
          <div className="w-full bg-slate-100 rounded-full h-2">
            <div
              className="bg-indigo-500 h-2 rounded-full transition-all duration-500"
              style={{ width: `${progressPct}%` }}
            />
          </div>
        </div>
      )}

      {/* Error */}
      {job.status === 'error' && job.error && (
        <div className="text-sm text-red-600 bg-red-50 border border-red-200 rounded-lg p-3 mb-3">
          {job.error}
        </div>
      )}

      {/* Logs */}
      <LogViewer logs={job.logs} />

      {/* Results */}
      {job.status === 'done' && job.result && (
        <ResultsPanel jobId={jobId} result={job.result} mode={resultMode} />
      )}
    </div>
  );
}
