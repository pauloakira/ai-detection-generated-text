// Ports (interfaces) declared by the Domain. Infrastructure implements them;
// the composition root injects the implementations. The UI never imports a
// concrete transport — it depends only on this interface.

import type { Analysis, ModelInfo, Result } from './entities';

export interface DetectorClient {
  analyze(text: string): Promise<Result<Analysis>>;
  listModels(): Promise<Result<readonly ModelInfo[]>>;
  health(): Promise<boolean>;
}
