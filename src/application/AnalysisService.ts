// Application layer — orchestrates use cases against the DetectorClient port.
// Holds no transport knowledge; depends only on the Domain.

import type { Analysis, ModelInfo, Result } from '../domain/entities';
import type { DetectorClient } from '../domain/ports';

export class AnalysisService {
  constructor(private readonly client: DetectorClient) {}

  async analyze(text: string): Promise<Result<Analysis>> {
    const trimmed = text.trim();
    if (trimmed.length === 0) {
      return { ok: false, error: 'Enter some text to analyze.' };
    }
    return this.client.analyze(trimmed);
  }

  listModels(): Promise<Result<readonly ModelInfo[]>> {
    return this.client.listModels();
  }
}
