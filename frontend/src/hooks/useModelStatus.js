import { useCallback, useEffect, useState } from 'react';
import { detectionService } from '../services/detectionService';

export function useModelStatus() {
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await detectionService.getModelStatus();
      setStatus(data);
      window.dispatchEvent(new CustomEvent('shdms:model-status-updated', { detail: data }));
    } catch (err) {
      setError(err?.message || 'Unable to verify YOLOv8 model status.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return { status, loading, error, refresh };
}
