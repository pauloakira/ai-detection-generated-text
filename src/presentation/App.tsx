// Presentation — a thin view over AnalysisService. React state stays local;
// the verdict is a function of what the Application layer returns.

import { useEffect, useMemo, useState } from 'react';
import { buildContainer, type Container } from '../composition/container';
import type { Analysis } from '../domain/entities';
import { VerdictCard } from './components/VerdictCard';

export function App() {
  const [container, setContainer] = useState<Container | null>(null);
  const [text, setText] = useState('');
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    buildContainer().then(setContainer);
  }, []);

  const canRun = useMemo(() => !!container && text.trim().length > 0 && !busy, [
    container,
    text,
    busy,
  ]);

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
      <h1>AI Text Detector</h1>
      <p className="subtitle">Paste text to check whether it was likely written by an LLM.</p>

      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Paste text here…"
        rows={10}
      />

      <button onClick={onAnalyze} disabled={!canRun}>
        {busy ? 'Analyzing…' : 'Analyze'}
      </button>

      {error && <p className="error">{error}</p>}
      {result && <VerdictCard analysis={result} />}
    </main>
  );
}
