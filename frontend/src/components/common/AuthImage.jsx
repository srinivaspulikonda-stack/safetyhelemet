import { useEffect, useState } from 'react';
import { ImageOff } from 'lucide-react';
import { fetchProtectedBlob } from '../../services/api';

export function AuthImage({ src, alt, className = '', fallbackText = 'No image' }) {
  const [objectUrl, setObjectUrl] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    let localUrl = null;
    setFailed(false);
    setObjectUrl(null);

    if (!src) {
      setFailed(true);
      return undefined;
    }

    fetchProtectedBlob(src)
      .then((blob) => {
        if (!active) return;
        localUrl = URL.createObjectURL(blob);
        setObjectUrl(localUrl);
      })
      .catch(() => {
        if (active) setFailed(true);
      });

    return () => {
      active = false;
      if (localUrl) {
        URL.revokeObjectURL(localUrl);
      }
    };
  }, [src]);

  if (failed) {
    return (
      <div
        className={`flex flex-col items-center justify-center bg-slate-100 text-slate-400 text-xs gap-1 ${className}`}
      >
        <ImageOff className="h-5 w-5" />
        <span>{fallbackText}</span>
      </div>
    );
  }

  if (!objectUrl) {
    return <div className={`animate-pulse bg-slate-200 ${className}`} />;
  }

  return <img src={objectUrl} alt={alt} className={className} />;
}
