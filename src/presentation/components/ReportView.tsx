// Final report. Wording presents results as evidence for a person to review,
// with the uncertain band always visible — never as a verdict on the author.

import type { DocumentReport, Share } from '../../domain/entities';
import { formatShare, pct } from '../../application/DocumentScan';

// Bars show raw band shares only (likely AI, uncertain, rest likely human), so the
// segments always add up to at most 100%.
function ShareBar({ ai, uncertain }: { ai: Share; uncertain: Share }) {
  const a = Math.min(1, Math.max(0, ai.estimate));
  const u = Math.min(1 - a, Math.max(0, uncertain.estimate));
  return (
    <div className="sharebar" aria-hidden>
      <span className="sharebar__ai" style={{ width: `${a * 100}%` }} />
      <span className="sharebar__unc" style={{ width: `${u * 100}%` }} />
      {ai.low !== null && ai.high !== null && (
        <span className="sharebar__ci" style={{ left: `${ai.low * 100}%`, width: `${(ai.high - ai.low) * 100}%` }} />
      )}
    </div>
  );
}

const STOP: Record<string, string> = {
  complete: 'every passage scored',
  target_margin: 'stopped when the margin was small enough',
  exhausted: 'every passage ended up sampled',
  max_fraction: 'stopped at the sampling cap',
  sprt_all_ai: 'stopped early: sampled passages were consistently flagged',
  sprt_all_human: 'stopped early: sampled passages were consistently unflagged',
};

export function ReportView({ report, onJump }: { report: DocumentReport; onJump: (index: number) => void }) {
  const quick = report.strategy === 'sampled_estimate';
  return (
    <section className="report">
      <h2>Summary for review</h2>
      <p className="report__headline">
        <strong>{formatShare(report.aiShareObserved)}</strong> of passages are flagged likely AI,{' '}
        <strong>{formatShare(report.uncertainShare)}</strong> uncertain and{' '}
        <strong>{pct(report.humanShare.estimate)}</strong> likely human
        {quick ? ' (estimated from a sample, 95% interval)' : ''}.
        {report.correctionApplied && (
          <> Allowing for the detectors' known error rates, an estimated{' '}
            <strong>{formatShare(report.aiShare)}</strong> of passages are AI-written.</>
        )}
        {report.nNotScorable > 0 && (
          <> Excluded as not scorable: <strong>{pct(report.notScorableShare, 1)}</strong> ({report.nNotScorable} of {report.nWindows} passages).</>
        )}
      </p>
      <ShareBar ai={report.aiShareObserved} uncertain={report.uncertainShare} />
      <p className="report__disclaimer">{report.disclaimer}</p>

      <dl className="report__meta">
        <div><dt>Method</dt><dd>{quick ? 'Quick estimate (stratified sample)' : 'Full scan (every passage)'} — {STOP[report.stopReason] ?? report.stopReason}</dd></div>
        <div><dt>Scored</dt><dd>{report.nScored} of {report.nWindows} passages · {report.nNotScorable} not scorable ({pct(report.notScorableShare, 1)}) · full detectors on {report.nExpensive}</dd></div>
        <div><dt>Calibration</dt><dd>{report.calibrated ? report.calibrationVersion : 'uncalibrated'} · correction: {report.correction}</dd></div>
        {report.correctionApplied && (
          <div><dt>Corrected estimate</dt><dd>{formatShare(report.aiShare)} AI-written (raw flag rate {formatShare(report.aiShareObserved)}); chapters show raw counts</dd></div>
        )}
        <div><dt>Detectors</dt><dd>{report.detectors.join(', ')} ({report.tier} tier)</dd></div>
        <div><dt>Time</dt><dd>{(report.elapsedMs / 1000).toFixed(1)} s</dd></div>
      </dl>

      <h3>By chapter</h3>
      <table className="chapters">
        <thead>
          <tr><th>Chapter</th><th>Passages</th><th>Likely AI</th><th>Uncertain</th><th>Not scorable</th><th /></tr>
        </thead>
        <tbody>
          {report.chapters.map((c) => (
            <tr key={c.index}>
              <td><a href={`#chapter-${c.index}`}>{c.title}</a></td>
              <td>{quick ? `${c.nScored} / ${c.nWindows}` : c.nWindows}</td>
              <td>{c.nScored ? `${c.nFlagged} of ${c.nScored} (${pct(c.aiShare.estimate)})` : '–'}</td>
              <td>{c.nScored ? `${c.nUncertain} of ${c.nScored} (${pct(c.uncertainShare.estimate)})` : '–'}</td>
              <td>{c.nNotScorable}</td>
              <td className="chapters__bar"><ShareBar ai={c.aiShare} uncertain={c.uncertainShare} /></td>
            </tr>
          ))}
        </tbody>
      </table>

      <h3>Flagged passages ({report.flagged.length})</h3>
      <p className="muted">
        Confidence is about how settled a passage's result is, not how high its score is: it is
        low when the score is near the flag threshold or the detectors disagree.
      </p>
      {report.flagged.length === 0 ? (
        <p className="muted">No passage crossed the flag threshold.</p>
      ) : (
        <ul className="flagged">
          {report.flagged.map((w) => (
            <li key={w.index}>
              <button className="linklike" onClick={() => onJump(w.index)}>
                Passage {w.index + 1}
              </button>{' '}
              · {report.chapters.find((c) => c.index === w.chapterIndex)?.title ?? ''} · score {pct(w.score)} · {w.confidence} confidence
              {w.confidenceNote
                ? <span className="muted">: {w.confidenceNote}</span>
                : <span className="muted"> ({Object.entries(w.signals).map(([k, v]) => `${k} ${pct(v)}`).join(', ')})</span>}
            </li>
          ))}
        </ul>
      )}

      {report.notes.length > 0 && (
        <ul className="notes">
          {report.notes.map((n) => <li key={n}>{n}</li>)}
        </ul>
      )}
    </section>
  );
}
