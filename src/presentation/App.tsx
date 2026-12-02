// Presentation — thin views over the Application services. Two workflows:
// paste a short text, or analyse a long document (thesis) passage by passage.

import { useEffect, useMemo, useState } from 'react';
import { buildContainer, type Container } from '../composition/container';
import type { Analysis } from '../domain/entities';
import { DocumentPanel } from './components/DocumentPanel';
import { StatusBadge } from './components/StatusBadge';
import { VerdictCard } from './components/VerdictCard';

type Tab = 'document' | 'text';

export function App() {
  const [container, setContainer] = useState<Container | null>(null);
  const [tab, setTab] = useState<Tab>('document');
  const [text, setText] = useState('');
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    buildContainer().then(setContainer);
  }, []);

  const canRun = useMemo(() => !!container && text.trim().length > 0 && !busy, [container, text, busy]);

  async function onAnalyze() {
    if (!container) return;
    setBusy(true);
    setError(null);
    const res = await container.analysis.analyze(text);
    if (res.ok) setResult(res.value);
    else setError(res.error);
    setBusy(false);
  }

  return (
    <main className="app">
      <header className="appheader">
        <div>
          <h1>AI Text Detector</h1>
          <p className="subtitle">Local, offline evidence about LLM-generated text — for review, not a verdict.</p>
        </div>
        {container && <StatusBadge service={container.documents} />}
      </header>

      <nav className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'document'} className={tab === 'document' ? 'on' : ''} onClick={() => setTab('document')}>
          Document
        </button>
        <button role="tab" aria-selected={tab === 'text'} className={tab === 'text' ? 'on' : ''} onClick={() => setTab('text')}>
          Paste text
        </button>
      </nav>

      {tab === 'document' && container && <DocumentPanel service={container.documents} />}

      {tab === 'text' && (
        <>
          <textarea value={text} onChange={(e) => setText(e.target.value)} placeholder="Paste text here…" rows={10} />
          <button onClick={onAnalyze} disabled={!canRun}>
            {busy ? 'Analyzing…' : 'Analyze'}
          </button>
          {error && <p className="error">{error}</p>}
          {result && <VerdictCard analysis={result} />}
        </>
      )}
    </main>
  );
}
