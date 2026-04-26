import { useState, useCallback } from 'react';
import { Database, Cpu } from 'lucide-react';
import GeneratorForm from './components/GeneratorForm';
import JobStatus from './components/JobStatus';
import JobHistory from './components/JobHistory';
import './index.css';

interface ActiveJob {
  jobId: string;
  mode: 'fim' | 'huim';
}

export default function App() {
  const [activeJob, setActiveJob] = useState<ActiveJob | null>(null);
  const [historyRefresh, setHistoryRefresh] = useState(0);

  const handleJobCreated = useCallback((jobId: string, mode: 'fim' | 'huim') => {
    setActiveJob({ jobId, mode });
    setHistoryRefresh((n) => n + 1);
  }, []);

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-10">
        <div className="max-w-6xl mx-auto px-4 py-3 flex items-center gap-3">
          <div className="flex items-center gap-2 text-indigo-600">
            <Database size={22} />
            <Cpu size={22} />
          </div>
          <div>
            <h1 className="text-base font-bold text-slate-800 leading-tight">
              TER Synthetic Dataset Generator
            </h1>
            <p className="text-xs text-slate-500">
              Hybrid-model · FIM &amp; HUIM transactional datasets
            </p>
          </div>
        </div>
      </header>

      {/* Main layout */}
      <main className="max-w-6xl mx-auto px-4 py-6 grid grid-cols-1 lg:grid-cols-[400px_1fr] gap-6 items-start">
        {/* Left column: form + history */}
        <div className="space-y-5">
          <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
            <h2 className="text-sm font-bold text-slate-700 mb-4 uppercase tracking-wide">
              Configuration
            </h2>
            <GeneratorForm onJobCreated={handleJobCreated} />
          </div>

          <JobHistory
            onSelect={(jobId) =>
              setActiveJob((prev) => ({ jobId, mode: prev?.mode ?? 'fim' }))
            }
            activeJobId={activeJob?.jobId ?? null}
            refreshTrigger={historyRefresh}
          />
        </div>

        {/* Right column: active job */}
        <div>
          {activeJob ? (
            <div>
              <h2 className="text-sm font-bold text-slate-700 mb-3 uppercase tracking-wide">
                Job Results
              </h2>
              <JobStatus
                key={activeJob.jobId}
                jobId={activeJob.jobId}
                mode={activeJob.mode}
              />
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center h-64 text-slate-400 border-2 border-dashed border-slate-200 rounded-xl">
              <Database size={36} className="mb-3 opacity-40" />
              <p className="text-sm">Submit a generation job to see results here</p>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
