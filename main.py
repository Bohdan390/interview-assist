import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from src.gui.chat_window import ChatWindow


def main():
	app = QApplication(sys.argv)
	window = ChatWindow()
	window.setWindowFlag(Qt.WindowStaysOnTopHint, True)
	window.show()
	sys.exit(app.exec())


if __name__ == "__main__":
	main()
