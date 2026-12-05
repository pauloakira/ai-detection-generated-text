// Ports (interfaces) declared by the Domain. Infrastructure implements them;
// the composition root injects the implementations. The UI never imports a
// concrete transport — it depends only on this interface.

import type {
  Analysis,
  DocumentEvent,
  DocumentMode,
  ModelInfo,
  Result,
  SystemStatus,
} from './entities';

export interface DocumentRequest {
  readonly file: File;
  readonly mode: DocumentMode;
  readonly targetMargin?: number;
}

export interface DetectorClient {
  analyze(text: string): Promise<Result<Analysis>>;
  listModels(): Promise<Result<readonly ModelInfo[]>>;
  status(): Promise<Result<SystemStatus>>;
  health(): Promise<boolean>;
  /** Upload a document and receive streamed events until the report (or an error). */
  analyzeDocument(
    request: DocumentRequest,
    onEvent: (event: DocumentEvent) => void,
    signal?: AbortSignal,
  ): Promise<Result<void>>;
}
