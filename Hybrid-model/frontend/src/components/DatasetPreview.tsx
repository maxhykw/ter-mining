import { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, Loader2, AlertCircle } from 'lucide-react';
import { downloadUrl } from '../api/client';

interface Props {
  jobId: string;
  hasItemNames: boolean;
}

type Transaction = string[]; // resolved names or raw IDs

const PAGE_SIZE = 20;

async function fetchText(url: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.text();
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json() as Promise<T>;
}

export default function DatasetPreview({ jobId, hasItemNames }: Props) {
  const [transactions, setTransactions] = useState<Transaction[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(0);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        setLoading(true);
        setError(null);

        // Fetch raw dataset
        const raw = await fetchText(downloadUrl(jobId, 'dataset'));
        const lines = raw.trim().split('\n').filter(Boolean);

        // Optionally resolve item IDs → names
        let names: Record<string, string> = {};
        if (hasItemNames) {
          try {
            names = await fetchJson<Record<string, string>>(
              downloadUrl(jobId, 'item_names')
            );
          } catch {
            // Names are optional — fall back to raw IDs
          }
        }

        const parsed: Transaction[] = lines.map((line) =>
          line.trim().split(/\s+/).map((id) => names[id] ?? `#${id}`)
        );

        if (!cancelled) setTransactions(parsed);
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load');
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    return () => { cancelled = true; };
  }, [jobId, hasItemNames]);

  if (loading) {
    return (
      <div className="flex items-center gap-2 text-slate-500 text-sm py-6 justify-center">
        <Loader2 size={16} className="animate-spin" /> Loading dataset…
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center gap-2 text-red-500 text-sm py-4">
        <AlertCircle size={15} /> {error}
      </div>
    );
  }

  const totalPages = Math.ceil(transactions.length / PAGE_SIZE);
  const slice = transactions.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);

  return (
    <div>
      {/* Summary */}
      <p className="text-xs text-slate-500 mb-3">
        {transactions.length.toLocaleString()} transactions total — showing{' '}
        {page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, transactions.length)}
      </p>

      {/* Table */}
      <div className="overflow-x-auto rounded-lg border border-slate-200">
        <table className="w-full text-sm border-collapse">
          <thead>
            <tr className="bg-slate-50">
              <th className="text-left px-3 py-2 font-medium text-slate-600 w-16 border-b border-slate-200">
                #
              </th>
              <th className="text-left px-3 py-2 font-medium text-slate-600 border-b border-slate-200">
                Items
              </th>
              <th className="text-right px-3 py-2 font-medium text-slate-600 w-20 border-b border-slate-200">
                Length
              </th>
            </tr>
          </thead>
          <tbody>
            {slice.map((tx, i) => (
              <tr
                key={page * PAGE_SIZE + i}
                className={i % 2 === 0 ? 'bg-white' : 'bg-slate-50'}
              >
                <td className="px-3 py-1.5 text-slate-400 font-mono text-xs tabular-nums">
                  {page * PAGE_SIZE + i + 1}
                </td>
                <td className="px-3 py-1.5">
                  <div className="flex flex-wrap gap-1">
                    {tx.map((item, j) => (
                      <span
                        key={j}
                        className="inline-block bg-indigo-50 text-indigo-700 text-xs px-1.5 py-0.5 rounded font-mono"
                      >
                        {item}
                      </span>
                    ))}
                  </div>
                </td>
                <td className="px-3 py-1.5 text-right text-slate-500 tabular-nums font-mono text-xs">
                  {tx.length}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      {totalPages > 1 && (
        <div className="flex items-center justify-center gap-3 mt-3">
          <button
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            disabled={page === 0}
            className="p-1 rounded hover:bg-slate-100 disabled:opacity-30 disabled:cursor-not-allowed"
          >
            <ChevronLeft size={16} />
          </button>
          <span className="text-xs text-slate-600">
            Page {page + 1} / {totalPages}
          </span>
          <button
            onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            disabled={page === totalPages - 1}
            className="p-1 rounded hover:bg-slate-100 disabled:opacity-30 disabled:cursor-not-allowed"
          >
            <ChevronRight size={16} />
          </button>
        </div>
      )}
    </div>
  );
}
