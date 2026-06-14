from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QStyleFactory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from laba3.app import Lab3QtApp
else:
    from .app import Lab3QtApp


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle(QStyleFactory.create("Fusion"))
    app.setFont(QFont("Helvetica Neue", 12))
    window = Lab3QtApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

