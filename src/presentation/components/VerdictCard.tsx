// Renders a verdict with its per-detector signal breakdown. The breakdown is
// deliberately visible: no single detector is trusted alone, and an `uncertain`
// verdict is shown honestly rather than forced into human/AI (§8).

import type { Analysis } from '../../domain/entities';

const LABELS: Record<Analysis['verdict'], string> = {
  human: 'Likely human-written',
  ai_generated: 'Likely AI-generated',
  uncertain: 'Uncertain',
};

export function VerdictCard({ analysis }: { analysis: Analysis }) {
  const pct = Math.round(analysis.score * 100);
  return (
    <section className={`verdict verdict--${analysis.verdict}`}>
      <div className="verdict__headline">
        <span className="verdict__label">{LABELS[analysis.verdict]}</span>
        <span className="verdict__confidence">{analysis.confidence} confidence</span>
      </div>
      <div className="verdict__score">AI-probability: {pct}%</div>

      <table className="verdict__signals">
        <thead>
          <tr>
            <th>Detector</th>
            <th>Version</th>
            <th>Score</th>
          </tr>
        </thead>
        <tbody>
          {analysis.signals.map((s) => (
            <tr key={s.detector}>
              <td>{s.detector}</td>
              <td>{s.version}</td>
              <td>{s.score.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <footer className="verdict__meta">
        model set {analysis.modelSetVersion} · {analysis.elapsedMs} ms
      </footer>
    </section>
  );
}
