from typing import Iterable

import numpy as np

try:
	from numpy.typing import NDArray
except Exception:
	NDArray = np.ndarray  # type: ignore


def to_mono(pcm: NDArray[np.int16]) -> NDArray[np.int16]:
	if pcm.ndim == 1:
		return pcm
	# average channels safely using int32 accumulator to avoid overflow
	acc = pcm.astype(np.int32)
	mono = acc.mean(axis=1).round().astype(np.int16)
	return mono


def resample_int16(pcm: NDArray[np.int16], src_rate: int, dst_rate: int) -> NDArray[np.int16]:
	if src_rate == dst_rate:
		return pcm
	# Prefer high-quality bandlimited sinc resampling if available
	try:
		import samplerate  # type: ignore
		pcm_float = pcm.astype(np.float32) / 32768.0
		ratio = dst_rate / float(src_rate)
		out = samplerate.resample(pcm_float, ratio, "sinc_best")
		return np.clip(out * 32768.0, -32768, 32767).astype(np.int16)
	except Exception:
		# Fallback to linear interpolation
		ratio = dst_rate / float(src_rate)
		src_idx = np.arange(0, len(pcm))
		dst_length = int(len(pcm) * ratio)
		dst_pos = np.linspace(0, len(pcm) - 1, num=dst_length)
		pcm_float = pcm.astype(np.float32)
		interp = np.interp(dst_pos, src_idx, pcm_float)
		return np.clip(interp, -32768, 32767).astype(np.int16)


def normalize_rms_int16(pcm: NDArray[np.int16], target_rms: float = 3000.0) -> NDArray[np.int16]:
	"""Normalize RMS loudness to target (int16 domain), with limiting to avoid clipping.

	target_rms ~3000 (~-16 dBFS) is a good starting point for ASR.
	"""
	if pcm.size == 0:
		return pcm
	pcm_i32 = pcm.astype(np.int32)
	rms = float(np.sqrt(np.mean(pcm_i32.astype(np.float64) ** 2)))
	if rms < 1e-6:
		return pcm
	gain = target_rms / rms
	out = pcm_i32.astype(np.float64) * gain
	out = np.clip(out, -32768, 32767).astype(np.int16)
	return out
