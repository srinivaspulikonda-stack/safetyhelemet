/**
 * Lightweight Web Audio API warning beep utility for safety helmet violations.
 * Zero external audio files required; persists mute preference in localStorage.
 */

const SOUND_PREF_KEY = 'shdms_alert_sound_enabled';

let sharedAudioCtx = null;
let lastBeepAtMs = 0;

function getAudioContext() {
  if (typeof window === 'undefined') return null;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  if (!sharedAudioCtx) {
    sharedAudioCtx = new AudioCtx();
  }
  return sharedAudioCtx;
}

export function isAlertSoundEnabled() {
  try {
    const saved = localStorage.getItem(SOUND_PREF_KEY);
    return saved === null ? true : saved === 'true';
  } catch {
    return true;
  }
}

export function setAlertSoundEnabled(enabled) {
  try {
    localStorage.setItem(SOUND_PREF_KEY, String(Boolean(enabled)));
  } catch {
    // Ignore storage quota errors
  }
}

/** Call inside a user click gesture (Start Camera / Detect) to satisfy browser autoplay rules. */
export function unlockAlertAudio() {
  try {
    const ctx = getAudioContext();
    if (ctx && ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
  } catch {
    // Audio unavailable
  }
}

/**
 * Play a clear two-pulse industrial safety warning beep.
 * @param {object} options
 * @param {number} [options.cooldownMs=2500] Minimum gap between consecutive beeps.
 * @param {boolean} [options.force=false] Bypass cooldown & mute toggle (for "Test Beep").
 */
export function playViolationBeep({ cooldownMs = 2500, force = false } = {}) {
  if (!force && !isAlertSoundEnabled()) return false;

  const nowMs = Date.now();
  if (!force && nowMs - lastBeepAtMs < cooldownMs) return false;

  try {
    const ctx = getAudioContext();
    if (!ctx) return false;
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }

    lastBeepAtMs = nowMs;
    const baseTime = ctx.currentTime;

    // Two crisp square/triangle pulses at 880 Hz -> 1175 Hz
    const pulses = [
      { start: 0.0, duration: 0.14, freq: 880 },
      { start: 0.2, duration: 0.18, freq: 1175 },
    ];

    pulses.forEach(({ start, duration, freq }) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(freq, baseTime + start);

      gain.gain.setValueAtTime(0.001, baseTime + start);
      gain.gain.exponentialRampToValueAtTime(0.18, baseTime + start + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, baseTime + start + duration);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(baseTime + start);
      osc.stop(baseTime + start + duration + 0.02);
    });
    return true;
  } catch {
    return false;
  }
}
