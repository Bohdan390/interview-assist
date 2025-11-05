from typing import Optional

import os
import urllib.request
import contextlib
from PySide6.QtCore import Qt, Slot, QThread, QObject, Signal
from PySide6.QtGui import QColor, QPalette, QFontDatabase, QFont
from PySide6.QtWidgets import QWidget, QVBoxLayout, QScrollArea, QFrame, QLabel, QApplication, QPushButton, QHBoxLayout
from PySide6.QtWidgets import QSizePolicy, QLineEdit, QTextEdit

from .transcribe_worker import TranscribeWorker


class Bubble(QFrame):
	def __init__(self, text: str, align_right: bool):
		super().__init__()
		self.setObjectName("bubbleRight" if align_right else "bubbleLeft")
		self.setStyleSheet(
			"""
			#bubbleLeft {
				border-radius: 12px;
				background: #f0f2f5;
				padding: 4px 10px;
			}
			#bubbleRight {
				border-radius: 12px;
				background: #d1e7ff;
				padding: 4px 10px;
			}
			QLabel {
				border: none;
			}
			"""
		)
		layout = QVBoxLayout(self)
		self.label = QLabel(text)
		self.label.setWordWrap(True)
		layout.addWidget(self.label)
		layout.setContentsMargins(8, 4, 8, 4)
		self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
		self.label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

	def set_text(self, text: str):
		self.label.setText(text)


class ChatWindow(QWidget):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("Interviewer Transcriber")
		self.resize(520, 680)

		self.scroll_area = QScrollArea(self)
		self.scroll_area.setWidgetResizable(True)

		self.container = QWidget()
		self.vbox = QVBoxLayout(self.container)
		self.container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
		self.vbox.setSpacing(2)
		self.vbox.setContentsMargins(4, 4, 4, 4)
		self.vbox.addStretch(1)

		self.scroll_area.setWidget(self.container)

		root = QVBoxLayout(self)
		root.setSpacing(4)
		root.setContentsMargins(4, 4, 4, 4)

		# Controls
		controls = QHBoxLayout()
		self.start_btn = QPushButton("Start")
		self.start_btn.clicked.connect(self.start_transcribing)
		controls.addWidget(self.start_btn)
		controls.addStretch(1)
		root.addLayout(controls)

		root.addWidget(self.scroll_area)

		# Text input area (ChatGPT style)
		input_frame = QFrame()
		input_frame.setStyleSheet("""
			QFrame {
				background: #f8f9fa;
				border-top: 1px solid #e1e5e9;
				padding: 8px;
			}
		""")
		input_layout = QHBoxLayout(input_frame)
		
		self.text_input = QLineEdit()
		self.text_input.setPlaceholderText("Type your message here...")
		self.text_input.setStyleSheet("""
			QLineEdit {
				border: 1px solid #d1d5db;
				border-radius: 8px;
				padding: 8px;
				font-size: 14px;
				background: white;
				color: #000000;
				height: 20px;
			}
			QLineEdit:focus {
				border-color: #3b82f6;
			}
		""")
		# Ensure the input can receive text
		self.text_input.setEnabled(True)
		self.text_input.setReadOnly(False)
		self.text_input.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
		# QLineEdit has returnPressed signal built-in
		self.text_input.returnPressed.connect(self._send_typed_message)
		
		# Add text change signal for debugging
		
		self.send_btn = QPushButton("Send")
		self.send_btn.setStyleSheet("""
			QPushButton {
				background: #3b82f6;
				color: white;
				border: none;
				border-radius: 6px;
				padding: 8px 16px;
				font-weight: 500;
			}
			QPushButton:hover {
				background: #2563eb;
			}
			QPushButton:pressed {
				background: #1d4ed8;
			}
		""")
		self.send_btn.clicked.connect(self._send_typed_message)
		
		input_layout.addWidget(self.text_input, 1)
		input_layout.addWidget(self.send_btn, 0)
		root.addWidget(input_frame)

		# Try to ensure Inter font is available system-independently
		self._ensure_inter_font()

		self.setStyleSheet(
			"""
			QWidget { font-size: 14px; font-family: "Inter", "Segoe UI", Arial, sans-serif; }
			#bubbleSummary {
				border-radius: 10px;
				background: #fff6cc; /* light yellow */
				padding: 6px 10px;
			}
			#bubbleAIReply {
				border-radius: 10px;
				background: #e9f7ef; /* light green */
				padding: 6px 10px;
				border: 1px solid #b7e1c1;
			}
			"""
		)

		# Worker wiring (lazy init on Start)
		self._thread: Optional[QThread] = None
		self._worker: Optional[TranscribeWorker] = None
		self._partial_bubble: Optional[Bubble] = None
		# Track committed sentences to avoid duplicates when partial/final overlap
		self._committed_recent: list[str] = []
		self._max_committed_keep = 50
		# Summarization state
		self._finalized_sentences: list[str] = []
		self._since_last_summary: list[str] = []
		self._finalized_count: int = 0
		self._cumulative_summary: str = ""
		# Collected text history (all displayed texts)
		self._all_text: list[str] = []
		# Background worker for OpenAI (F2) to avoid UI blocking
		self._ai_worker: Optional[_AIWorker] = None

		# Remove keyboard grab that might interfere with text input
		# self.grabKeyboard()

	@Slot()
	def start_transcribing(self):
		if self._thread is not None:
			return
		self._thread = QThread(self)
		self._worker = TranscribeWorker()
		self._worker.moveToThread(self._thread)
		self._thread.started.connect(self._worker.run)
		self._worker.finished.connect(self._thread.quit)
		self._worker.finished.connect(self._worker.deleteLater)
		self._thread.finished.connect(self._on_thread_finished)
		self._worker.partial_text.connect(self._update_partial)
		self._worker.interviewer_text.connect(self._commit_final)
		self._worker.status.connect(self._show_status)
		self._worker.error.connect(self._show_error)
		self._thread.start()
		self.start_btn.setEnabled(False)

	def _on_thread_finished(self):
		if self._thread:
			self._thread.deleteLater()
		self._thread = None
		self._worker = None
		self.start_btn.setEnabled(True)

	@Slot(str)
	def _update_partial(self, text: str):
		if not text:
			return
		# Promote any completed sentences from the partial text
		completed, remainder = self._split_completed_sentences(text)
		for sent in completed:
			if not self._already_committed(sent):
				self._add_final_sentence(sent)
		# Update or create the live partial bubble with the remainder
		live_text = remainder.strip()
		if live_text:
			if self._partial_bubble is None:
				self._partial_bubble = Bubble(live_text, align_right=False)
				self.vbox.insertWidget(self.vbox.count() - 1, self._partial_bubble)
			else:
				self._partial_bubble.set_text(live_text)
		else:
			# No remainder; remove partial bubble if present
			if self._partial_bubble is not None:
				self._partial_bubble.setParent(None)
				self._partial_bubble = None
		QApplication.processEvents()
		self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())

	@Slot(str)
	def _commit_final(self, text: str):
		if not text:
			return
		# Replace the partial bubble and promote finalized sentences
		if self._partial_bubble is not None:
			self._partial_bubble.setParent(None)
			self._partial_bubble = None
		completed, remainder = self._split_completed_sentences(text, treat_all_as_complete=True)
		for sent in completed:
			if not self._already_committed(sent):
				self._add_final_sentence(sent)
		# If the recognizer finalized without punctuation, still commit the remainder
		rem = remainder.strip()
		if rem and not self._already_committed(rem):
			self._add_final_sentence(rem)
		QApplication.processEvents()
		self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())

	@Slot(str)
	def _show_status(self, text: str):
		self._add_bubble(text, align_right=False)

	@Slot(str)
	def _show_error(self, text: str):
		self._add_bubble("Error: " + text, align_right=False)

	def _add_bubble(self, text: str, align_right: bool):
		if not text:
			return
		bubble = Bubble(text, align_right)
		self.vbox.insertWidget(self.vbox.count() - 1, bubble)
		QApplication.processEvents()
		self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())

	def _emit_summary(self) -> None:
		# Build source text: cumulative summary + latest 10 sentences
		source_chunks: list[str] = []
		if self._cumulative_summary.strip():
			source_chunks.append(self._cumulative_summary.strip())
		if self._since_last_summary:
			source_chunks.append(" ".join(self._since_last_summary))
		text = "\n".join(source_chunks)
		summary = self._summarize(text)
		if summary:
			self._cumulative_summary = summary
			# Show summary bubble
			frame = QFrame()
			frame.setObjectName("bubbleSummary")
			frame.setStyleSheet(self.styleSheet())
			lay = QVBoxLayout(frame)
			lab = QLabel(summary)
			lab.setWordWrap(True)
			lay.addWidget(lab)
			lay.setContentsMargins(8, 4, 8, 4)
			self.vbox.insertWidget(self.vbox.count() - 1, frame)
			self._since_last_summary.clear()
			QApplication.processEvents()
			self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())

	def _summarize(self, text: str, max_sentences: int = 2, max_chars: int = 320) -> str:
		import re
		if not text.strip():
			return ""
		# Split to sentences
		sents = re.split(r"(?<=[.!?])\s+", text.strip())
		# Tokenize and compute term frequencies
		stop = {
			"the","a","an","and","or","but","if","in","on","at","to","for","of","is","are","was","were","be","been","being","with","as","by","it","that","this","these","those","from"
		}
		freq: dict[str, int] = {}
		for s in sents:
			for tok in re.findall(r"[a-zA-Z0-9']+", s.lower()):
				if tok in stop:
					continue
				freq[tok] = freq.get(tok, 0) + 1
		# Score sentences
		scored = []
		for s in sents:
			score = 0
			for tok in re.findall(r"[a-zA-Z0-9']+", s.lower()):
				if tok in stop:
					continue
				score += freq.get(tok, 0)
			scored.append((score, s))
		# Pick top sentences, preserving original order by stable sort on score desc
		scored.sort(key=lambda x: x[0], reverse=True)
		picked = [s for _, s in scored[:max_sentences]]
		# Preserve original order of appearance
		picked_sorted = [s for s in sents if s in picked]
		out = " ".join(picked_sorted).strip()
		if len(out) > max_chars:
			out = out[:max_chars].rsplit(" ", 1)[0] + "…"
		return out

	def _ensure_inter_font(self) -> None:
		"""Load Inter font at runtime if not installed, then set app font."""
		try:
			# Store under the module directory to avoid permission issues
			fonts_dir = os.path.join(os.path.dirname(__file__), "assets", "fonts")
			os.makedirs(fonts_dir, exist_ok=True)
			# Support both TTF and OTF files
			candidates = [
				os.path.join(fonts_dir, "Inter-Regular.ttf"),
			]
			font_path = next((p for p in candidates if os.path.isfile(p)), "")
			font_id = QFontDatabase.addApplicationFont(font_path)
			if font_id != -1:
				families = QFontDatabase.applicationFontFamilies(font_id)
				if families:
					QApplication.setFont(QFont(families[0]))
		except Exception:
			# Best-effort only; fall back to system fonts if anything fails
			pass

	def _split_completed_sentences(self, text: str, treat_all_as_complete: bool = False) -> tuple[list[str], str]:
		"""Split text into complete sentences and a remainder fragment.

		If treat_all_as_complete is True, everything is treated as complete sentences.
		"""
		import re
		text = text.strip()
		if not text:
			return [], ""
		
		# More flexible approach: look for natural sentence boundaries
		# 1. Traditional punctuation: . ! ? followed by space or end
		# 2. Natural pauses: longer pauses (multiple spaces, line breaks)
		# 3. Conversational markers: common transition words that often end thoughts
		completed: list[str] = []
		remainder_start = 0
		
		# First, find sentences ending with punctuation
		punctuation_pattern = re.compile(r"([^.!?]*[.!?])(\s+|$)")
		pos = 0
		for m in punctuation_pattern.finditer(text):
			sentence = m.group(1).strip()
			if sentence:
				completed.append(sentence)
				pos = m.end()
				remainder_start = pos
		
		# Then, look for natural breaks in remaining text (longer pauses, transitions)
		remaining_text = text[remainder_start:].strip()
		if remaining_text and not treat_all_as_complete:
			# Look for natural breaks: multiple spaces, or common transition words
			natural_breaks = re.compile(r"(\s{2,}|\n+)")
			parts = natural_breaks.split(remaining_text)
			if len(parts) > 1:
				# Take the first part as a complete sentence if it's substantial
				first_part = parts[0].strip()
				if len(first_part) > 10:  # Only if substantial
					completed.append(first_part)
					# Find where this part ends in the original text
					start_idx = text.find(first_part, remainder_start)
					if start_idx != -1:
						remainder_start = start_idx + len(first_part)
		
		if treat_all_as_complete:
			if remainder_start < len(text):
				completed.append(text[remainder_start:].strip())
			return completed, ""
		
		remainder = text[remainder_start:].strip()
		return completed, remainder

	def _already_committed(self, sentence: str) -> bool:
		key = sentence.strip()
		return any(key == s for s in self._committed_recent)

	def _remember_committed(self, sentence: str) -> None:
		self._committed_recent.append(sentence.strip())
		if len(self._committed_recent) > self._max_committed_keep:
			self._committed_recent = self._committed_recent[-self._max_committed_keep:]

	def _add_final_sentence(self, sentence: str) -> None:
		if not sentence.strip():
			return
		final_bubble = Bubble(sentence.strip(), align_right=False)
		self.vbox.insertWidget(self.vbox.count() - 1, final_bubble)
		self._all_text.append(sentence.strip())
		self._remember_committed(sentence)
		# Summarization tracking
		self._finalized_sentences.append(sentence.strip())
		self._since_last_summary.append(sentence.strip())
		self._finalized_count += 1
		if self._finalized_count % 10 == 0:
			self._emit_summary()

	def closeEvent(self, event):
		if self._worker is not None:
			self._worker.stop()
			event.accept()
			return
		event.accept()

	def keyPressEvent(self, event):
		# F2 triggers sending to OpenAI
		if event.key() == Qt.Key_F2:
			self._send_to_openai()
			return
		return super().keyPressEvent(event)


	def _send_to_openai(self):
		# Build payload: cumulative summary + current unsummarized sentences
		summary = self._cumulative_summary.strip()
		junk = " ".join(self._since_last_summary).strip()
		prompt = self._build_openai_prompt(summary, junk)
		self._show_status("Asking AI…")
		# Avoid double-start
		if self._ai_worker is not None:
			return
		self._ai_worker = _AIWorker(prompt)
		self._ai_worker.finished.connect(self._on_ai_finished)
		self._ai_worker.error.connect(self._on_ai_error)
		self._ai_worker.start()

	def _on_ai_finished(self, reply: str):
		self._show_ai_reply(reply)
		if self._ai_worker is not None:
			self._ai_worker.deleteLater()
		self._ai_worker = None

	def _on_ai_error(self, err: str):
		self._show_error(f"OpenAI error: {err}")
		if self._ai_worker is not None:
			self._ai_worker.deleteLater()
		self._ai_worker = None

	def _build_openai_prompt(self, summary: str, junk: str) -> str:
		parts = []
		parts.append("You are the interviewee replying to the interviewer. The 'summary' below paraphrases what the interviewer has said/asked so far. The 'new context' are the most recent additions that may include the latest question or follow‑ups. Compose a single reply that sounds natural, conversational, and human — not robotic or templated.")
		parts.append("Guidelines: keep it concise but complete; answer the question directly; include any brief clarifications if needed; avoid repeating the interviewer's words verbatim; use first‑person (I, my); be polite and collaborative; do not format as a list unless explicitly asked; no headers; no prefix like 'Answer:'; NO GREETINGS like 'Hi', 'Hello', 'Hey' - this is mid-interview, just answer directly.")
		
		# Add your perspective and analysis
		parts.append("IMPORTANT: Consider the context and your perspective on what's being discussed. Think about:")
		parts.append("- What is the interviewer really asking or trying to understand?")
		parts.append("- What are the key points or themes in this conversation?")
		parts.append("- What details or nuances should you address?")
		parts.append("- How can you provide thoughtful, detailed responses that show you understand the topic?")
		
		if summary:
			parts.append(f"Summary (interviewer so far):\n{summary}")
		if junk:
			parts.append(f"New context (latest interviewer statements):\n{junk}")
		
		parts.append("Your detailed, thoughtful reply (as the interviewee):")
		return "\n\n".join(parts)

	def _show_ai_reply(self, reply: str):
		if not reply:
			return
		frame = QFrame()
		frame.setObjectName("bubbleAIReply")
		frame.setStyleSheet(self.styleSheet())
		lay = QVBoxLayout(frame)
		lab = QLabel(reply)
		lab.setWordWrap(True)
		lay.addWidget(lab)
		lay.setContentsMargins(8, 4, 8, 4)
		self.vbox.insertWidget(self.vbox.count() - 1, frame)
		QApplication.processEvents()
		self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())

	def _send_typed_message(self):
		"""Handle typed messages from the text input."""
		text = self.text_input.text().strip()
		if not text:
			return
		
		# Clear the input
		self.text_input.clear()
		
		# Add as user message (right-aligned)
		self._add_user_message(text)
		
		# Send to AI for response in background
		summary = self._cumulative_summary.strip()
		prompt = self._build_openai_prompt(summary, text)
		self._show_status("Asking AI…")
		if self._ai_worker is not None:
			return
		self._ai_worker = _AIWorker(prompt)
		self._ai_worker.finished.connect(self._on_ai_finished)
		self._ai_worker.error.connect(self._on_ai_error)
		self._ai_worker.start()

	def _add_user_message(self, text: str):
		"""Add a user-typed message as a right-aligned bubble."""
		if not text:
			return
		bubble = Bubble(text, align_right=True)
		self.vbox.insertWidget(self.vbox.count() - 1, bubble)
		QApplication.processEvents()
		self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())


class _AIWorker(QThread):
	finished = Signal(str)
	error = Signal(str)

	def __init__(self, prompt: str):
		super().__init__()
		self._prompt = prompt

	def run(self):
		try:
			reply = _call_openai(self._prompt)
			self.finished.emit(reply)
		except Exception as e:
			self.error.emit(str(e))


def _call_openai(prompt: str) -> str:
	# Minimal dependency-free call using requests if available, else urllib
	import os, json
	api_key = os.environ.get("OPENAI_API_KEY")
	if not api_key:
		# Try reading from openai_api_key.txt in project root or src/gui
		module_dir = os.path.dirname(__file__)
		project_root = os.path.abspath(os.path.join(module_dir, "..", ".."))
		candidates = [
			os.path.join(project_root, "openai_api_key.txt"),
			os.path.join(module_dir, "openai_api_key.txt"),
		]
		for path in candidates:
			if os.path.isfile(path):
				with open(path, "r", encoding="utf-8") as f:
					api_key = f.read().strip()
					break
	if not api_key:
		raise RuntimeError("OPENAI_API_KEY not set")
	url = "https://api.openai.com/v1/chat/completions"
	body = {
		"model": "gpt-4o-mini",
		"messages": [
			{"role": "system", "content": "You are the interviewee. Answer naturally, no greetings."},
			{"role": "user", "content": prompt},
		],
		"temperature": 0.7,
		"max_tokens": 300,
	}
	try:
		import requests  # type: ignore
		resp = requests.post(url, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, data=json.dumps(body), timeout=30)
		resp.raise_for_status()
		data = resp.json()
		reply = data["choices"][0]["message"]["content"].strip()
		return reply
	except Exception:
		# Fallback to urllib
		import urllib.request
		req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
		with urllib.request.urlopen(req, timeout=30) as r:
			data = json.loads(r.read().decode("utf-8"))
			reply = data["choices"][0]["message"]["content"].strip()
			return reply
