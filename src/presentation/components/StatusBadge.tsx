// Shows which detector tier is active and whether results are calibrated.
// Polls while heavy models are still loading in the background.

import { useEffect, useState } from 'react';
import type { SystemStatus } from '../../domain/entities';
import type { DocumentScanService } from '../../application/DocumentScan';

export function StatusBadge({ service }: { service: DocumentScanService }) {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let timer: number | undefined;
    let alive = true;
    const poll = async () => {
      const res = await service.status();
      if (!alive) return;
      if (res.ok) {
        setStatus(res.value);
        setOffline(false);
        if (res.value.loading) timer = window.setTimeout(poll, 2000);
      } else {
        setOffline(true);
        timer = window.setTimeout(poll, 3000);
      }
    };
    poll();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [service]);

  if (offline) return <span className="badge badge--error">Detector offline</span>;
  if (!status) return <span className="badge">Connecting…</span>;
  const heavy = status.models.filter((m) => m.status !== 'ready' && m.status !== 'not_trained');
  const title = status.models.map((m) => `${m.name}: ${m.status}${m.detail ? ` (${m.detail})` : ''}`).join('\n');
  return (
    <span className="badges" title={title}>
      <span className={`badge badge--${status.tier}`}>
        {status.tier === 'standard' ? 'Standard tier' : 'Lite tier'}
        {status.loading ? ' · loading models…' : ''}
      </span>
      <span className={`badge ${status.calibrated ? '' : 'badge--warn'}`}>
        {status.calibrated ? `calibration ${status.calibrationVersion}` : 'uncalibrated'}
      </span>
      {!status.loading && heavy.length > 0 && status.tier === 'lite' && (
        <span className="badge badge--warn">heavy models unavailable</span>
      )}
    </span>
  );
}
