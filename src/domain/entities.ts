// Domain entities & value objects — pure TS, no React/Tauri/transport imports.
// Mirrors the backend domain vocabulary so the contract stays legible on both
// sides (see docs/research-software_engineer.md §4, §7).

export type Verdict = 'human' | 'ai_generated' | 'uncertain';
export type Confidence = 'low' | 'medium' | 'high';

export interface Signal {
  readonly detector: string;
  readonly version: string;
  readonly score: number; // 0..1 probability of AI-generated
}

export interface Analysis {
  readonly verdict: Verdict;
  readonly score: number;
  readonly confidence: Confidence;
  readonly signals: readonly Signal[];
  readonly modelSetVersion: string;
  readonly elapsedMs: number;
}

export interface ModelInfo {
  readonly name: string;
  readonly version: string;
  readonly description: string;
  readonly loaded: boolean;
}

// Expected failures are modeled as values, not thrown (convention §9).
export type Result<T, E = string> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly error: E };
