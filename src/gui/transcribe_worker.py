from typing import Optional

from PySide6.QtCore import QObject, QThread, Signal

import os
import contextlib
import json
import zipfile
import urllib.request
import shutil
import numpy as np
from vosk import Model, KaldiRecognizer

from src.audio.loopback import LoopbackCapture
from src.audio.utils import to_mono, resample_int16, normalize_rms_int16


DEFAULT_MODEL_NAME = "vosk-model-small-en-us-0.15"
DEFAULT_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
DEFAULT_MODEL_DIR = os.path.join("models", DEFAULT_MODEL_NAME)


class TranscribeWorker(QObject):
	interviewer_text = Signal(str)
	partial_text = Signal(str)
	status = Signal(str)
	error = Signal(str)
	finished = Signal()

	def __init__(self, model_path: Optional[str] = None):
		super().__init__()
		self._stop = False
		default_path = os.environ.get("VOSK_MODEL", DEFAULT_MODEL_DIR)
		self._model_path = model_path or default_path

	def stop(self):
		self._stop = True

	def _ensure_model(self) -> str:
		path = self._model_path
		if os.path.isdir(path):
			return path
		# Create models dir
		base_dir = os.path.dirname(path) or "."
		os.makedirs(base_dir, exist_ok=True)
		zip_path = os.path.join(base_dir, DEFAULT_MODEL_NAME + ".zip")
		self.status.emit("Downloading Vosk model (~50MB)…")
		urllib.request.urlretrieve(DEFAULT_MODEL_URL, zip_path)
		self.status.emit("Extracting model…")
		with zipfile.ZipFile(zip_path, "r") as zf:
			zf.extractall(base_dir)
		# Cleanup zip
		with contextlib.suppress(Exception):
			os.remove(zip_path)
		# If extracted folder name differs, try to detect
		if not os.path.isdir(path):
			# find first folder that starts with DEFAULT_MODEL_NAME
			for entry in os.listdir(base_dir):
				candidate = os.path.join(base_dir, entry)
				if os.path.isdir(candidate) and entry.startswith(DEFAULT_MODEL_NAME):
					path = candidate
					break
		return path

	def run(self):
		lb = None
		try:
			lb = LoopbackCapture(frames_per_buffer=1024)
			lb.start()
			self._model_path = self._ensure_model()
			model = Model(self._model_path)
			rec = KaldiRecognizer(model, 16000)
			rec.SetWords(True)

			for chunk in lb.frames():
				if self._stop:
					break
				mono = to_mono(chunk)
				mono16k = resample_int16(mono, lb.sample_rate, 16000)
				mono16k = normalize_rms_int16(mono16k, target_rms=3000.0)
				# Feed bytes to recognizer
				if rec.AcceptWaveform(mono16k.tobytes()):
					# Final result
					res = json.loads(rec.Result())
					text = res.get("text", "").strip()
					if text:
						self.interviewer_text.emit(text)
				else:
					# Partial hypothesis
					part = json.loads(rec.PartialResult()).get("partial", "").strip()
					if part:
						self.partial_text.emit(part)
		except Exception as e:
			self.error.emit(str(e))
		finally:
			if lb is not None:
				lb.close()
			self.finished.emit()
