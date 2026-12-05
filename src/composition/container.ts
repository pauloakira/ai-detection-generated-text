// Composition root — wires adapters into services once. The rest of the app
// receives services, never constructs infrastructure.

import { AnalysisService } from '../application/AnalysisService';
import { DocumentScanService } from '../application/DocumentScan';
import { HttpDetectorClient, type SidecarConfig } from '../infrastructure/HttpDetectorClient';

// Resolve where the sidecar lives. In the packaged app the Rust shell picks a
// free port and a per-launch token and exposes them via a Tauri command; in
// browser dev we fall back to a fixed URL from Vite env.
async function resolveSidecar(): Promise<SidecarConfig> {
  // @ts-expect-error — injected only inside the Tauri webview
  const tauri = globalThis.__TAURI__;
  if (tauri?.core?.invoke) {
    const info = (await tauri.core.invoke('sidecar_info')) as { url: string; token: string };
    return { baseUrl: info.url, token: info.token };
  }
  return { baseUrl: import.meta.env.VITE_SIDECAR_URL ?? 'http://127.0.0.1:8756' };
}

export interface Container {
  readonly analysis: AnalysisService;
  readonly documents: DocumentScanService;
}

export async function buildContainer(): Promise<Container> {
  const config = await resolveSidecar();
  const client = new HttpDetectorClient(config);
  return { analysis: new AnalysisService(client), documents: new DocumentScanService(client) };
}
