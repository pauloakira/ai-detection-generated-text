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

// --- Long-document analysis (thesis scale) ---------------------------------------

export type DocumentMode = 'full' | 'quick';
export type Band = 'likely_ai' | 'uncertain' | 'likely_human' | 'not_scorable';

export interface ChapterInfo {
  readonly index: number;
  readonly title: string;
  readonly start: number;
  readonly end: number;
}

export interface WindowMeta {
  readonly index: number;
  readonly chapterIndex: number;
  readonly start: number;
  readonly end: number;
  readonly words: number;
}

export interface DocumentInfo {
  readonly name: string;
  readonly mode: DocumentMode;
  readonly text: string;
  readonly chapters: readonly ChapterInfo[];
  readonly windows: readonly WindowMeta[];
  readonly dropped: Readonly<Record<string, number>>;
}

export interface WindowScore {
  readonly index: number;
  readonly chapterIndex: number;
  readonly start: number;
  readonly end: number;
  readonly score: number | null; // null when the passage is not scorable
  readonly cheapScore: number | null;
  readonly band: Band;
  readonly confidence: Confidence;
  /** Why the confidence is what it is (distance to threshold, detector agreement). */
  readonly confidenceNote: string;
  readonly stage: 'cheap' | 'full' | 'skipped';
  readonly signals: Readonly<Record<string, number>>;
}

/** A proportion with an optional 95% interval (null = no sampling error). */
export interface Share {
  readonly estimate: number;
  readonly low: number | null;
  readonly high: number | null;
  readonly margin: number | null;
}

export interface ChapterSummary {
  readonly index: number;
  readonly title: string;
  readonly nWindows: number;
  readonly nNotScorable: number;
  readonly nScored: number;
  readonly nFlagged: number;
  readonly nUncertain: number;
  /** Raw band shares (never error-corrected); with the likely-human rest they sum to 1. */
  readonly aiShare: Share;
  readonly uncertainShare: Share;
  readonly meanScore: number | null;
}

export interface DocumentReport {
  readonly strategy: 'full_scan' | 'sampled_estimate';
  readonly nWindows: number;
  readonly nNotScorable: number;
  readonly nScored: number;
  readonly notScorableShare: number;
  readonly nExpensive: number;
  /** Headline estimate: error-corrected when `correctionApplied`, else = aiShareObserved. */
  readonly aiShare: Share;
  /** Raw band shares: aiShareObserved + uncertainShare + humanShare = 1. */
  readonly aiShareObserved: Share;
  readonly uncertainShare: Share;
  readonly humanShare: Share;
  readonly chapters: readonly ChapterSummary[];
  readonly flagged: readonly WindowScore[];
  readonly calibrationVersion: string;
  readonly calibrated: boolean;
  readonly correction: string;
  readonly correctionApplied: boolean;
  readonly tier: string;
  readonly detectors: readonly string[];
  readonly stopReason: string;
  readonly elapsedMs: number;
  readonly notes: readonly string[];
  readonly disclaimer: string;
}

export type DocumentEvent =
  | { readonly kind: 'document'; readonly document: DocumentInfo }
  | { readonly kind: 'progress'; readonly phase: string; readonly done: number; readonly total: number }
  | { readonly kind: 'window'; readonly window: WindowScore }
  | { readonly kind: 'estimate'; readonly nSampled: number; readonly nWindows: number; readonly aiShare: Share }
  | { readonly kind: 'report'; readonly report: DocumentReport }
  | { readonly kind: 'error'; readonly message: string };

export interface SystemStatus {
  readonly tier: 'lite' | 'standard';
  readonly loading: boolean;
  readonly modelsDirAvailable: boolean;
  readonly calibrationVersion: string;
  readonly calibrated: boolean;
  readonly models: readonly (ModelInfo & { readonly status: string; readonly detail: string })[];
}
