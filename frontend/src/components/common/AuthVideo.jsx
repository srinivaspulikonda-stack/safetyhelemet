import { useEffect, useState } from 'react';
import { Loader2, VideoOff } from 'lucide-react';
import { fetchProtectedBlob } from '../../services/api';

export function AuthVideo({ src, className = '' }) {
  const [objectUrl, setObjectUrl] = useState(null);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    let localUrl = null;
    setLoading(true);
    setFailed(false);
    setObjectUrl(null);

    if (!src) {
      setLoading(false);
      setFailed(true);
      return undefined;
    }

    fetchProtectedBlob(src)
      .then((blob) => {
        if (!active) return;
        localUrl = URL.createObjectURL(blob);
        setObjectUrl(localUrl);
        setLoading(false);
      })
      .catch(() => {
        if (active) {
          setLoading(false);
          setFailed(true);
        }
      });

    return () => {
      active = false;
      if (localUrl) {
        URL.revokeObjectURL(localUrl);
      }
    };
  }, [src]);

  if (loading) {
    return (
      <div className={`flex flex-col items-center justify-center bg-slate-900 text-slate-300 gap-2 ${className}`}>
        <Loader2 className="h-7 w-7 animate-spin text-orange-500" />
        <span className="text-xs">Loading processed video...</span>
      </div>
    );
  }

  if (failed || !objectUrl) {
    return (
      <div className={`flex flex-col items-center justify-center bg-slate-900 text-slate-400 gap-2 ${className}`}>
        <VideoOff className="h-7 w-7" />
        <span className="text-xs">Unable to preview video. You can still download the file.</span>
      </div>
    );
  }

  return <video src={objectUrl} controls playsInline className={className} />;
}
