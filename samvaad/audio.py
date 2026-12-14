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


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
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


def telephone_band(pcm: np.ndarray) -> np.ndarray:
    """Simulate an 8 kHz phone line: 16k -> 8k -> 16k (loses everything above 4 kHz)."""
    x = pcm.astype(np.float32) / 32768
    y = resample(resample(x, 16000, 8000), 8000, 16000)
    return float_to_pcm16(y)
