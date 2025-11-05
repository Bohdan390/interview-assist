import threading
import queue
import contextlib
from typing import Generator, Optional

import numpy as np
import pyaudiowpatch as pyaudio


class LoopbackCapture:
	"""Capture system output via WASAPI loopback (Windows only).

	Produces raw PCM int16 numpy arrays of shape (num_frames, num_channels).
	"""

	def __init__(self, frames_per_buffer: int = 1024):
		self.frames_per_buffer = frames_per_buffer
		self._pyaudio = pyaudio.PyAudio()
		self._device_info = self._pyaudio.get_default_wasapi_loopback()
		if self._device_info is None:
			raise RuntimeError("WASAPI loopback device not found. Ensure you're on Windows with a WASAPI-capable device.")
		self._stream = None
		self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=64)
		self._stop_event = threading.Event()

	@property
	def sample_rate(self) -> int:
		return int(self._device_info["defaultSampleRate"])  # type: ignore[index]

	@property
	def num_channels(self) -> int:
		return int(self._device_info["maxInputChannels"])  # type: ignore[index]

	def _callback(self, in_data, frame_count, time_info, status_flags):
		# Convert bytes -> int16 numpy with shape (frames, channels)
		try:
			pcm = np.frombuffer(in_data, dtype=np.int16)
			if self.num_channels > 1:
				pcm = pcm.reshape(-1, self.num_channels)
			self._q.put_nowait(pcm)
		except queue.Full:
			pass
		return (None, pyaudio.paContinue)

	def start(self):
		if self._stream is not None:
			return
		self._stop_event.clear()
		self._stream = self._pyaudio.open(
			format=pyaudio.paInt16,
			channels=self.num_channels,
			rate=self.sample_rate,
			input=True,
			input_device_index=int(self._device_info["index"]),  # type: ignore[index]
			frames_per_buffer=self.frames_per_buffer,
			stream_callback=self._callback,
		)
		self._stream.start_stream()

	def stop(self):
		self._stop_event.set()
		if self._stream is not None:
			with contextlib.suppress(Exception):
				self._stream.stop_stream()
			with contextlib.suppress(Exception):
				self._stream.close()
			self._stream = None

	def close(self):
		self.stop()
		with contextlib.suppress(Exception):
			self._pyaudio.terminate()

	def frames(self) -> Generator[np.ndarray, None, None]:
		"""Yield PCM int16 frames from the loopback device."""
		while not self._stop_event.is_set():
			try:
				chunk = self._q.get(timeout=0.1)
				yield chunk
			except queue.Empty:
				continue
