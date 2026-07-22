// Infrastructure adapter — implements the DetectorClient port over loopback
// HTTP to the Python sidecar. This is the ONLY place that knows about URLs,
// headers, and the wire shape (§7). It maps snake_case JSON -> domain entities.

import type { Analysis, ModelInfo, Result } from '../domain/entities';
import type { DetectorClient } from '../domain/ports';

export interface SidecarConfig {
  readonly baseUrl: string; // e.g. http://127.0.0.1:8756
  readonly token?: string; // per-launch bearer token injected by the Rust shell
}

export class HttpDetectorClient implements DetectorClient {
  constructor(private readonly config: SidecarConfig) {}

  private headers(): HeadersInit {
    const h: Record<string, string> = { 'Content-Type': 'application/json' };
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
      if (!res.ok) return { ok: false, error: `Backend error (${res.status})` };
      const data = await res.json();
      return { ok: true, value: toAnalysis(data) };
    } catch (e) {
      return { ok: false, error: `Cannot reach detector: ${(e as Error).message}` };
    }
  }

  async listModels(): Promise<Result<readonly ModelInfo[]>> {
    try {
      const res = await fetch(`${this.config.baseUrl}/models`, { headers: this.headers() });
      if (!res.ok) return { ok: false, error: `Backend error (${res.status})` };
      const data = (await res.json()) as ModelInfo[];
      return { ok: true, value: data };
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
