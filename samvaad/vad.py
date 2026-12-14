"""Streaming utterance segmenter built on Silero VAD (v5 ONNX, run with onnxruntime).

Feed arbitrary-sized int16 PCM (16 kHz mono); get back complete utterances. Parameters are exposed because
the VAD trade-off (endpointing delay vs. cutting a sentence in half) is one of the report experiments.
"""
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parent / "silero_vad.onnx"
CHUNK = 512      # samples per VAD step at 16 kHz (32 ms)
CONTEXT = 64     # samples of look-back the v5 model expects in front of every chunk


class SileroVAD:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(MODEL), sess_options=opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.ctx = np.zeros((1, CONTEXT), dtype=np.float32)

    def prob(self, chunk_i16: np.ndarray) -> float:
        x = chunk_i16.astype(np.float32)[None, :] / 32768.0
        inp = np.concatenate([self.ctx, x], axis=1)
        out, self.state = self.sess.run(None, {"input": inp, "state": self.state,
                                               "sr": np.array(16000, dtype=np.int64)})
        self.ctx = inp[:, -CONTEXT:]
        return float(out[0][0])


class Segmenter:
    def __init__(self, threshold=0.5, min_silence_ms=600, min_speech_ms=250, pad_ms=250, max_utt_s=25):
        self.vad = SileroVAD()
        self.th = threshold
        self.sil_chunks = max(1, int(min_silence_ms / 32))
        self.min_speech = int(min_speech_ms * 16)
        self.pad = int(pad_ms * 16)
        self.max_len = int(max_utt_s * 16000)
        self.reset()

    def reset(self):
        self.vad.reset()
        self.buf = np.zeros(0, dtype=np.int16)      # samples not yet fed to the VAD
        self.pre = np.zeros(0, dtype=np.int16)      # rolling pre-roll while idle
        self.utt = []                               # chunks of the current utterance
        self.in_speech = False
        self.silence = 0
        self.speech_samples = 0

    def feed(self, pcm: np.ndarray):
        """-> list of (utterance_int16, end_detected_perf_counter)."""
        done = []
        self.buf = np.concatenate([self.buf, pcm])
        while len(self.buf) >= CHUNK:
            chunk, self.buf = self.buf[:CHUNK], self.buf[CHUNK:]
            p = self.vad.prob(chunk)
            if not self.in_speech:
                if p >= self.th:
                    self.in_speech, self.silence, self.speech_samples = True, 0, CHUNK
                    self.utt = [self.pre, chunk]
                else:
                    self.pre = np.concatenate([self.pre, chunk])[-self.pad:]
            else:
                self.utt.append(chunk)
                if p >= self.th:
                    self.silence = 0
                    self.speech_samples += CHUNK
                else:
                    self.silence += 1
                total = sum(len(c) for c in self.utt)
                if self.silence >= self.sil_chunks or total >= self.max_len:
                    if self.speech_samples >= self.min_speech:
                        done.append((np.concatenate(self.utt), time.perf_counter()))
                    self.utt, self.in_speech, self.pre = [], False, np.zeros(0, dtype=np.int16)
                    self.vad.reset()
        return done

    def flush(self):
        if self.in_speech and self.speech_samples >= self.min_speech:
            u = np.concatenate(self.utt)
            self.utt, self.in_speech = [], False
            return [(u, time.perf_counter())]
        return []
