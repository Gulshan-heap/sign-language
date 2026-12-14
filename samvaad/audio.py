"""Small audio helpers (PCM16 <-> WAV, noise mixing, resampling)."""
import io
import wave

import numpy as np

from config import SAMPLE_RATE


def pcm16_to_wav(pcm: "np.ndarray | bytes", sr: int = SAMPLE_RATE) -> bytes:
    data = pcm.tobytes() if isinstance(pcm, np.ndarray) else pcm
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data)
    return buf.getvalue()


def load_audio_16k(path: str) -> np.ndarray:
    """Read any file soundfile understands -> mono int16 @16 kHz."""
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        x = resample(x, sr, SAMPLE_RATE)
    return float_to_pcm16(x)


def bandpass(x: np.ndarray, sr: int, lo_hz: float = 0.0, hi_hz: float | None = None) -> np.ndarray:
    """Ideal (FFT brick-wall) band-pass filter: keeps lo_hz..hi_hz, zeroes everything else."""
    X = np.fft.rfft(x.astype(np.float64))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    X[(f < lo_hz) | (f > (hi_hz if hi_hz is not None else sr / 2))] = 0
    return np.fft.irfft(X, n=len(x)).astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear-interpolation resampler. When downsampling, content above the new Nyquist frequency is removed
    first; without this anti-aliasing step it would fold back into the speech band (aliasing)."""
    if sr_in == sr_out:
        return x
    if sr_out < sr_in:
        x = bandpass(x, sr_in, 0, 0.5 * sr_out)
    n = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def float_to_pcm16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def add_noise(pcm: np.ndarray, snr_db: float, rng=None) -> np.ndarray:
    """Add white Gaussian noise at a target SNR (dB). Used by the noise-robustness experiment."""
    rng = rng or np.random.default_rng(0)
    x = pcm.astype(np.float32) / 32768
    p_sig = float(np.mean(x ** 2)) + 1e-12
    noise = rng.standard_normal(len(x)).astype(np.float32) * np.sqrt(p_sig / (10 ** (snr_db / 10)))
    return float_to_pcm16(x + noise)


def telephone_band(pcm: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulate a narrow-band telephone channel: only 300-3400 Hz survives (ITU-T G.712 voice band)."""
    x = pcm.astype(np.float32) / 32768
    return float_to_pcm16(bandpass(x, sr, 300, 3400))
