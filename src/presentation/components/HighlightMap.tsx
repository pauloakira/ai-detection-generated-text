// Highlight map: a strip with one cell per passage (fills in live) and the
// document text tinted by the evidence band of the passages covering it.

import { memo, useMemo, useRef } from 'react';
import type { Band, DocumentInfo, WindowScore } from '../../domain/entities';
import { pct, segments } from '../../application/DocumentScan';

const BAND_LABEL: Record<Band, string> = {
  likely_ai: 'flagged: likely AI',
  uncertain: 'uncertain',
  likely_human: 'no strong AI signal',
  not_scorable: 'not scorable (mostly formulas or tables)',
};

export function Legend() {
  return (
    <div className="legend">
      <span><i className="sw sw--likely_ai" /> flagged for review</span>
      <span><i className="sw sw--uncertain" /> uncertain</span>
      <span><i className="sw sw--likely_human" /> no strong AI signal</span>
      <span><i className="sw sw--not_scorable" /> not scorable</span>
      <span><i className="sw sw--pending" /> not scored</span>
    </div>
  );
}

export function PassageStrip({
  document,
  scores,
  onSelect,
}: {
  document: DocumentInfo;
  scores: ReadonlyMap<number, WindowScore>;
  onSelect: (index: number) => void;
}) {
  return (
    <div className="strip" role="list" aria-label="Passages">
      {document.chapters.map((ch) => {
        const ws = document.windows.filter((w) => w.chapterIndex === ch.index);
        if (!ws.length) return null;
        return (
          <div className="strip__chapter" key={ch.index} title={ch.title} style={{ flexGrow: ws.length }}>
            {ws.map((w) => {
              const s = scores.get(w.index);
              return (
                <button
                  key={w.index}
                  role="listitem"
                  className={`strip__cell sw--${s ? s.band : 'pending'}`}
                  title={s ? `${ch.title} · passage ${w.index + 1}: ${pct(s.score)} (${BAND_LABEL[s.band]})` : `${ch.title} · passage ${w.index + 1}: not scored`}
                  onClick={() => onSelect(w.index)}
                />
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

export const DocumentText = memo(function DocumentText({
  document,
  scores,
  selected,
}: {
  document: DocumentInfo;
  scores: ReadonlyMap<number, WindowScore>;
  selected: number | null;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const segs = useMemo(() => segments(document.text, document.windows, scores), [document, scores]);
  const chapterStarts = useMemo(() => new Map(document.chapters.map((c) => [c.start, c])), [document]);

  return (
    <div className="doctext" ref={ref}>
      {segs.map((s) => {
        const ch = chapterStarts.get(s.start);
        const cls = s.score ? `hl hl--${s.score.band}` : s.windowIndex === null ? 'hl hl--none' : 'hl hl--pending';
        const isSel = selected !== null && s.score?.index === selected;
        return (
          <span key={s.start}>
            {ch && <span className="doctext__anchor" id={`chapter-${ch.index}`} />}
            <span
              className={`${cls}${isSel ? ' hl--selected' : ''}`}
              data-window={s.score?.index ?? s.windowIndex ?? undefined}
              title={s.score ? `Passage ${s.score.index + 1}: ${pct(s.score.score)} · ${BAND_LABEL[s.score.band]} · ${s.score.confidence} confidence${s.score.confidenceNote ? ` (${s.score.confidenceNote})` : ''}` : undefined}
            >
              {document.text.slice(s.start, s.end)}
            </span>
          </span>
        );
      })}
    </div>
  );
});
