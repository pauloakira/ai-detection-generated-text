// Long-document workflow: pick or drop a file, choose Full scan / Quick
// estimate, watch passages fill in live, then read the report.

import { useCallback, useReducer, useRef, useState } from 'react';
import type { DocumentEvent, DocumentMode } from '../../domain/entities';
import {
  ACCEPTED_EXTENSIONS,
  formatShare,
  initialScan,
  reduceScan,
  type DocumentScanService,
  type ScanState,
} from '../../application/DocumentScan';
import { DocumentText, Legend, PassageStrip } from './HighlightMap';
import { ReportView } from './ReportView';

type Action = { type: 'event'; event: DocumentEvent } | { type: 'reset'; status: ScanState['status'] } | { type: 'fail'; error: string };

function reducer(state: ScanState, action: Action): ScanState {
  switch (action.type) {
    case 'event':
      return reduceScan(state, action.event);
    case 'reset':
      return { ...initialScan, status: action.status };
    case 'fail':
      return state.status === 'done' ? state : { ...state, status: 'error', error: action.error };
  }
}

export function DocumentPanel({ service }: { service: DocumentScanService }) {
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<DocumentMode>('full');
  const [dragging, setDragging] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [state, dispatch] = useReducer(reducer, initialScan);
  const abort = useRef<AbortController | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const busy = state.status === 'uploading' || state.status === 'running';

  const start = useCallback(async () => {
    if (!file) return;
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setSelected(null);
    dispatch({ type: 'reset', status: 'uploading' });
    const res = await service.run(file, mode, (event) => dispatch({ type: 'event', event }), ctrl.signal);
    if (!res.ok) dispatch({ type: 'fail', error: res.error });
  }, [file, mode, service]);

  const jump = useCallback((index: number) => {
    setSelected(index);
    const el = document.querySelector(`[data-window="${index}"]`);
    el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, []);

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) setFile(f);
  };

  const doc = state.document;
  const progress = state.total ? Math.round((100 * state.done) / state.total) : 0;

  return (
    <div className="docpanel">
      <div
        className={`dropzone${dragging ? ' dropzone--over' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED_EXTENSIONS.join(',')}
          hidden
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        {file ? (
          <span><strong>{file.name}</strong> · {(file.size / 1024).toFixed(0)} KB — click or drop to change</span>
        ) : (
          <span>Drop a thesis or long document here, or click to choose (PDF, DOCX, TXT, Markdown)</span>
        )}
      </div>

      <div className="controls">
        <div className="modeswitch" role="radiogroup" aria-label="Analysis mode">
          <button role="radio" aria-checked={mode === 'full'} className={mode === 'full' ? 'on' : ''} onClick={() => setMode('full')} disabled={busy}>
            Full scan
          </button>
          <button role="radio" aria-checked={mode === 'quick'} className={mode === 'quick' ? 'on' : ''} onClick={() => setMode('quick')} disabled={busy}>
            Quick estimate
          </button>
        </div>
        <span className="muted modehelp">
          {mode === 'full'
            ? 'Scores every passage; the highlight map covers the whole document.'
            : 'Scores a stratified sample and estimates the share with a margin of error; faster on long documents.'}
        </span>
        {busy ? (
          <button className="secondary" onClick={() => abort.current?.abort()}>Cancel</button>
        ) : (
          <button onClick={start} disabled={!file}>Analyze document</button>
        )}
      </div>

      {state.error && <p className="error">{state.error}</p>}

      {(busy || doc) && (
        <div className="progress">
          <div className="progress__bar"><span style={{ width: `${state.status === 'done' ? 100 : progress}%` }} /></div>
          <span className="muted">
            {state.status === 'uploading' && 'Uploading and extracting text…'}
            {state.status === 'running' && `${state.phase || 'starting'} · ${state.done} / ${state.total} passages`}
            {state.status === 'done' && `Done · ${state.report?.nScored ?? state.scores.size} passages scored`}
            {state.status === 'error' && 'Stopped'}
          </span>
          {state.estimate && state.status === 'running' && (
            <span className="live-estimate">
              Running estimate: <strong>{formatShare(state.estimate.aiShare)}</strong> after {state.estimate.nSampled} samples
            </span>
          )}
        </div>
      )}

      {doc && (
        <>
          <div className="docmeta muted">
            {doc.name} · {doc.chapters.length} chapters · {doc.windows.length} passages of ~400 words
            {Object.keys(doc.dropped).length > 0 && (
              <> · excluded: {Object.entries(doc.dropped).filter(([, n]) => n > 0).map(([k, n]) => `${k.replace('_', ' ')} (${n.toLocaleString()} chars)`).join(', ')}</>
            )}
          </div>
          <Legend />
          <PassageStrip document={doc} scores={state.scores} onSelect={jump} />
        </>
      )}

      {state.report && <ReportView report={state.report} onJump={jump} />}

      {doc && (
        <section>
          <h2>Document</h2>
          <DocumentText document={doc} scores={state.scores} selected={selected} />
        </section>
      )}
    </div>
  );
}
