import { useEffect, useRef } from 'react';
import { Terminal } from 'lucide-react';

interface Props {
  logs: string[];
}

export default function LogViewer({ logs }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs.length]);

  if (logs.length === 0) return null;

  return (
    <div className="mt-4">
      <div className="flex items-center gap-2 mb-2 text-sm font-medium text-slate-600">
        <Terminal size={14} />
        Logs
      </div>
      <div className="bg-slate-900 text-green-400 rounded-lg p-3 font-mono text-xs max-h-48 overflow-y-auto">
        {logs.map((line, i) => (
          <div key={i} className="leading-5 whitespace-pre-wrap break-all">
            {line}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
