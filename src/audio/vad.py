from typing import Generator, Iterable, Optional

import numpy as np
import webrtcvad


class VadGate:
	"""Gate PCM16 mono 16 kHz audio stream into voiced segments.

	Input: iterable of int16 numpy arrays at 16 kHz mono.
	Output: yields numpy arrays for each voiced segment.
	"""

	def __init__(self, aggressiveness: int = 2, frame_ms: int = 20, max_silence_ms: int = 600):
		self.vad = webrtcvad.Vad(aggressiveness)
		self.frame_samples = int(16000 * frame_ms / 1000)
		self.max_silence_frames = max(1, max_silence_ms // frame_ms)

	def segment(self, pcm16_stream: Iterable[np.ndarray]) -> Generator[np.ndarray, None, None]:
		buffer = []
		silence_streak = 0

		for chunk in pcm16_stream:
			if chunk.ndim != 1:
				raise ValueError("VadGate expects mono int16 arrays")
			# Slice chunk into VAD-sized frames
			i = 0
			while i + self.frame_samples <= len(chunk):
				frame = chunk[i:i + self.frame_samples]
				i += self.frame_samples
				is_voiced = self.vad.is_speech(frame.tobytes(), 16000)
				if is_voiced:
					buffer.append(frame)
					silence_streak = 0
				else:
					if buffer:
						silence_streak += 1
						if silence_streak >= self.max_silence_frames:
							segment = np.concatenate(buffer, axis=0)
							buffer = []
							silence_streak = 0
							yield segment

		# Flush leftover voiced audio
		if buffer:
			yield np.concatenate(buffer, axis=0)
