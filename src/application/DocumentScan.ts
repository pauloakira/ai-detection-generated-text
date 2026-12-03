// Application layer — the long-document use case. `reduceScan` is a pure
// reducer from streamed events to view state, so the UI stays a thin view.

import type {
  DocumentEvent,
  DocumentInfo,
  DocumentMode,
  DocumentReport,
  Result,
  Share,
  WindowScore,
} from '../domain/entities';
import type { DetectorClient } from '../domain/ports';

export const ACCEPTED_EXTENSIONS = ['.pdf', '.docx', '.txt', '.md', '.markdown'] as const;
export const MAX_FILE_MB = 50;

export interface ScanState {
  readonly status: 'idle' | 'uploading' | 'running' | 'done' | 'error';
  readonly document: DocumentInfo | null;
  readonly scores: ReadonlyMap<number, WindowScore>; // by window index
  readonly phase: string;
  readonly done: number;
  readonly total: number;
  readonly estimate: { readonly nSampled: number; readonly aiShare: Share } | null;
  readonly report: DocumentReport | null;
  readonly error: string | null;
}

export const initialScan: ScanState = {
  status: 'idle',
  document: null,
  scores: new Map(),
  phase: '',
  done: 0,
  total: 0,
  estimate: null,
  report: null,
  error: null,
};

export function reduceScan(state: ScanState, event: DocumentEvent): ScanState {
  switch (event.kind) {
    case 'document':
      return { ...state, status: 'running', document: event.document, total: event.document.windows.length };
    case 'progress':
      return { ...state, phase: event.phase, done: event.done, total: event.total };
    case 'window': {
      const scores = new Map(state.scores);
      scores.set(event.window.index, event.window);
      return { ...state, scores };
    }
    case 'estimate':
      return { ...state, estimate: { nSampled: event.nSampled, aiShare: event.aiShare } };
    case 'report':
      return { ...state, status: 'done', report: event.report };
    case 'error':
      return { ...state, status: 'error', error: event.message };
  }
}

export function validateFile(file: File): string | null {
  const name = file.name.toLowerCase();
  if (!ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext))) {
    return `Unsupported file type. Use ${ACCEPTED_EXTENSIONS.join(', ')}.`;
  }
  if (file.size === 0) return 'The file is empty.';
  if (file.size > MAX_FILE_MB * 1024 * 1024) return `Files up to ${MAX_FILE_MB} MB are supported.`;
  return null;
}

export class DocumentScanService {
  constructor(private readonly client: DetectorClient) {}

  async run(
    file: File,
    mode: DocumentMode,
    onEvent: (event: DocumentEvent) => void,
    signal?: AbortSignal,
  ): Promise<Result<void>> {
    const invalid = validateFile(file);
    if (invalid) return { ok: false, error: invalid };
    return this.client.analyzeDocument({ file, mode }, onEvent, signal);
  }

  status() {
    return this.client.status();
  }
}

// --- presentation helpers (pure) ----------------------------------------------

export function pct(x: number | null | undefined, digits = 0): string {
  if (x === null || x === undefined) return '–';
  return `${(x * 100).toFixed(digits)}%`;
}

/** "24% ± 8%" when there is sampling error, "24%" otherwise. */
export function formatShare(s: Share): string {
  if (s.margin === null || s.margin === undefined) return pct(s.estimate);
  return `${pct(s.estimate)} ± ${pct(s.margin)}`;
}

export interface Segment {
  readonly start: number;
  readonly end: number;
  readonly score: WindowScore | null; // most suspicious scored window covering it
  readonly windowIndex: number | null; // any window covering it (scored or not)
}

/** Split the text at window boundaries; each segment takes the most suspicious
 * scored window covering it (overlaps resolve toward review, not away from it). */
export function segments(
  text: string,
  windows: DocumentInfo['windows'],
  scores: ReadonlyMap<number, WindowScore>,
): Segment[] {
  const cuts = new Set<number>([0, text.length]);
  for (const w of windows) {
    cuts.add(w.start);
    cuts.add(w.end);
  }
  const points = [...cuts].sort((a, b) => a - b);
  const sorted = [...windows].sort((a, b) => a.start - b.start);
  const out: Segment[] = [];
  let first = 0;
  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i];
    const b = points[i + 1];
    if (b <= a) continue;
    while (first < sorted.length && sorted[first].end <= a) first++;
    let best: WindowScore | null = null;
    let any: number | null = null;
    for (let j = first; j < sorted.length && sorted[j].start < b; j++) {
      const w = sorted[j];
      if (w.end <= a) continue;
      any ??= w.index;
      const s = scores.get(w.index);
      if (s && (!best || (s.score ?? -1) > (best.score ?? -1))) best = s;
    }
    out.push({ start: a, end: b, score: best, windowIndex: any });
  }
  return out;
}
