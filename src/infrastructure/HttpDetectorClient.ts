// Infrastructure adapter — implements the DetectorClient port over loopback
// HTTP to the Python sidecar. This is the ONLY place that knows about URLs,
// headers, and the wire shape (§7). It maps snake_case JSON -> domain entities.

import type {
  Analysis,
  ChapterSummary,
  DocumentEvent,
  DocumentInfo,
  DocumentReport,
  ModelInfo,
  Result,
  Share,
  SystemStatus,
  WindowScore,
} from '../domain/entities';
import type { DetectorClient, DocumentRequest } from '../domain/ports';
import { readSse } from './sse';

export interface SidecarConfig {
  readonly baseUrl: string; // e.g. http://127.0.0.1:8756
  readonly token?: string; // per-launch bearer token injected by the Rust shell
}

export class HttpDetectorClient implements DetectorClient {
  constructor(private readonly config: SidecarConfig) {}

  private headers(json = true): Record<string, string> {
    const h: Record<string, string> = json ? { 'Content-Type': 'application/json' } : {};
    if (this.config.token) h['Authorization'] = `Bearer ${this.config.token}`;
    return h;
  }

  async analyze(text: string): Promise<Result<Analysis>> {
    try {
      const res = await fetch(`${this.config.baseUrl}/analyze`, {
        method: 'POST',
        headers: this.headers(),
        body: JSON.stringify({ text }), // text in the body, never the URL
      });
      if (!res.ok) return { ok: false, error: await errorMessage(res) };
      const data = await res.json();
      return { ok: true, value: toAnalysis(data) };
    } catch (e) {
      return { ok: false, error: `Cannot reach detector: ${(e as Error).message}` };
    }
  }

  async listModels(): Promise<Result<readonly ModelInfo[]>> {
    try {
      const res = await fetch(`${this.config.baseUrl}/models`, { headers: this.headers() });
      if (!res.ok) return { ok: false, error: await errorMessage(res) };
      const data = (await res.json()) as ModelInfo[];
      return { ok: true, value: data };
    } catch (e) {
      return { ok: false, error: (e as Error).message };
    }
  }

  async status(): Promise<Result<SystemStatus>> {
    try {
      const res = await fetch(`${this.config.baseUrl}/models/status`, { headers: this.headers() });
      if (!res.ok) return { ok: false, error: await errorMessage(res) };
      const d = await res.json();
      return {
        ok: true,
        value: {
          tier: d.tier,
          loading: d.loading,
          modelsDirAvailable: d.models_dir_available,
          calibrationVersion: d.calibration.version,
          calibrated: d.calibration.calibrated,
          models: d.models,
        },
      };
    } catch (e) {
      return { ok: false, error: (e as Error).message };
    }
  }

  async health(): Promise<boolean> {
    try {
      const res = await fetch(`${this.config.baseUrl}/health`);
      return res.ok;
    } catch {
      return false;
    }
  }

  async analyzeDocument(
    request: DocumentRequest,
    onEvent: (event: DocumentEvent) => void,
    signal?: AbortSignal,
  ): Promise<Result<void>> {
    const form = new FormData();
    form.append('file', request.file, request.file.name);
    form.append('mode', request.mode);
    if (request.targetMargin !== undefined) form.append('target_margin', String(request.targetMargin));
    let res: Response;
    try {
      res = await fetch(`${this.config.baseUrl}/documents/analyze`, {
        method: 'POST',
        headers: this.headers(false), // the browser sets the multipart boundary
        body: form,
        signal,
      });
    } catch (e) {
      if ((e as Error).name === 'AbortError') return { ok: false, error: 'Cancelled.' };
      return { ok: false, error: `Cannot reach detector: ${(e as Error).message}` };
    }
    if (!res.ok || !res.body) return { ok: false, error: await errorMessage(res) };
    try {
      for await (const raw of readSse(res.body)) {
        const ev = toDocumentEvent(raw.event, JSON.parse(raw.data));
        if (ev) onEvent(ev);
        if (ev?.kind === 'error') return { ok: false, error: ev.message };
      }
      return { ok: true, value: undefined };
    } catch (e) {
      if ((e as Error).name === 'AbortError') return { ok: false, error: 'Cancelled.' };
      return { ok: false, error: `Stream interrupted: ${(e as Error).message}` };
    }
  }
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (body?.error?.message) return body.error.message;
    if (body?.detail) return typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
  } catch {
    /* not JSON */
  }
  return `Backend error (${res.status})`;
}

function toAnalysis(data: any): Analysis {
  return {
    verdict: data.verdict,
    score: data.score,
    confidence: data.confidence,
    signals: data.signals,
    modelSetVersion: data.model_set_version,
    elapsedMs: data.elapsed_ms,
  };
}

function toShare(s: any): Share {
  return { estimate: s.estimate, low: s.low, high: s.high, margin: s.margin };
}

function toWindow(w: any): WindowScore {
  return {
    index: w.index,
    chapterIndex: w.chapter_index,
    start: w.start,
    end: w.end,
    score: w.score,
    cheapScore: w.cheap_score,
    band: w.band,
    confidence: w.confidence,
    confidenceNote: w.confidence_note ?? '',
    stage: w.stage,
    signals: w.signals ?? {},
  };
}

function toChapter(c: any): ChapterSummary {
  return {
    index: c.index,
    title: c.title,
    nWindows: c.n_windows,
    nNotScorable: c.n_not_scorable,
    nScored: c.n_scored,
    nFlagged: c.n_flagged ?? 0,
    nUncertain: c.n_uncertain ?? 0,
    aiShare: toShare(c.ai_share),
    uncertainShare: toShare(c.uncertain_share),
    meanScore: c.mean_score,
  };
}

function toReport(r: any): DocumentReport {
  return {
    strategy: r.strategy,
    nWindows: r.n_windows,
    nNotScorable: r.n_not_scorable,
    notScorableShare: r.not_scorable_share,
    nScored: r.n_scored,
    nExpensive: r.n_expensive,
    aiShare: toShare(r.ai_share),
    aiShareObserved: toShare(r.ai_share_observed),
    uncertainShare: toShare(r.uncertain_share),
    humanShare: toShare(r.human_share),
    chapters: r.chapters.map(toChapter),
    flagged: r.flagged.map(toWindow),
    calibrationVersion: r.calibration_version,
    calibrated: r.calibrated,
    correction: r.correction,
    correctionApplied: r.correction_applied ?? false,
    tier: r.tier,
    detectors: r.detectors,
    stopReason: r.stop_reason,
    elapsedMs: r.elapsed_ms,
    notes: r.notes,
    disclaimer: r.disclaimer,
  };
}

function toDocument(d: any): DocumentInfo {
  return {
    name: d.name,
    mode: d.mode,
    text: d.text,
    chapters: d.chapters,
    windows: d.windows.map((w: any) => ({
      index: w.index,
      chapterIndex: w.chapter_index,
      start: w.start,
      end: w.end,
      words: w.words,
    })),
    dropped: d.dropped,
  };
}

function toDocumentEvent(event: string, d: any): DocumentEvent | null {
  switch (event) {
    case 'document':
      return { kind: 'document', document: toDocument(d) };
    case 'progress':
      return { kind: 'progress', phase: d.phase, done: d.done, total: d.total };
    case 'window':
      return { kind: 'window', window: toWindow(d) };
    case 'estimate':
      return { kind: 'estimate', nSampled: d.n_sampled, nWindows: d.n_windows, aiShare: toShare(d.ai_share) };
    case 'report':
      return { kind: 'report', report: toReport(d) };
    case 'error':
      return { kind: 'error', message: d.message };
    default:
      return null;
  }
}
