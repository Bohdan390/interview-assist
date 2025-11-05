from typing import Iterable, Generator, Optional

import numpy as np
from faster_whisper import WhisperModel


class WhisperTranscriber:
	def __init__(self, model_size: str = "small", device: str = "cpu", compute_type: str = "float32"):
		self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

	def transcribe_segments(self, pcm16_segments: Iterable[np.ndarray]) -> Generator[str, None, None]:
		for segment in pcm16_segments:
			print("text")
			# Convert int16 mono 16k -> float32 in [-1, 1]
			audio = (segment.astype(np.float32) / 32768.0).copy()
			segments, _ = self.model.transcribe(audio=audio, language=None, vad_filter=False)
			text_parts = []
			for s in segments:
				if s.text:
					text_parts.append(s.text)
			text = " ".join(text_parts).strip()
			if text:
				yield text
