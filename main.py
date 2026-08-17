"""
main.py  –  Entry point for DocuScan Pro
Run with:  python main.py
"""

import sys
import os
import ctypes
from datetime import datetime

# Ensure the project root is on sys.path (needed when running from any CWD)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Fix: Qt plugin / DLL path on Windows (must run before Qt imports) ──────
def _fix_qt_plugin_path():
    try:
        import PyQt5

        qt5_dir = os.path.join(os.path.dirname(PyQt5.__file__), "Qt5")
        plugins_dir = os.path.join(qt5_dir, "plugins")
        platforms_dir = os.path.join(plugins_dir, "platforms")
        qt_bin = os.path.join(qt5_dir, "bin")

        if os.path.isdir(plugins_dir):
            os.environ.setdefault("QT_PLUGIN_PATH", plugins_dir)
        if os.path.isdir(platforms_dir):
            os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", platforms_dir)

        # Ensure Qt runtime DLLs are discoverable by the process.
        if os.path.isdir(qt_bin):
            os.environ["PATH"] = qt_bin + os.pathsep + os.environ.get("PATH", "")
            add_dll = getattr(os, "add_dll_directory", None)
            if callable(add_dll):
                add_dll(qt_bin)

    except Exception:
        pass

_fix_qt_plugin_path()
# ────────────────────────────────────────────────────────────────────────────

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore    import Qt, QCoreApplication, QTimer
from PyQt5.QtGui     import QFont, QIcon

from ui.main_window import MainWindow
from ui.styles      import DARK_STYLE


def _log_startup_state(message: str):
    """Write startup visibility diagnostics to a local log file."""
    try:
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_startup.log")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")
    except Exception:
        pass


def _resource_path(*parts: str) -> str:
    """Resolve resource paths for both source and PyInstaller bundles."""
    base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, *parts)


def _run_ai_smoke_test(args: list[str]) -> int:
    """Hidden packaging check: process one image and write the AI output."""
    if len(args) < 2:
        return 2
    try:
        import cv2
        from modules.id_ai import process_id_image

        result = process_id_image(args[0])
        image = result.get("image")
        if not result.get("success") or image is None:
            return 1
        return 0 if cv2.imwrite(args[1], image) else 1
    except Exception:
        return 1


def main():
    # High-DPI support
    if not sys.platform.startswith("win"):
        QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QCoreApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    app.setApplicationName("ماسح المستندات")
    app.setOrganizationName("ماسح المستندات")
    app.setLayoutDirection(Qt.RightToLeft)
    app.setStyleSheet(DARK_STYLE)

    icon_path = _resource_path("assets", "app_icon.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    # Default modern UI font
    font = QFont("Segoe UI Variable Text", 10)
    app.setFont(font)

    window = MainWindow()
    if os.path.exists(icon_path):
        window.setWindowIcon(QIcon(icon_path))
    window.show()
    window.showNormal()

    # Ensure the first launch is visible and focused on Windows.
    def _bring_to_front():
        try:
            # Restore if hidden/minimized.
            if not window.isVisible():
                window.show()
            if window.isMinimized():
                window.showNormal()

            # Reset to normal, active state explicitly.
            window.setWindowState((window.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)

            window.show()
            window.raise_()
            window.activateWindow()

            # WinAPI nudge: restore + foreground for stubborn taskbar-only state.
            if sys.platform.startswith("win"):
                hwnd = int(window.winId())
                user32 = ctypes.windll.user32
                user32.ShowWindow(hwnd, 5)  # SW_SHOW
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                user32.SetWindowPos(hwnd, 0, 80, 80, 0, 0, 0x0001 | 0x0004 | 0x0040)
                user32.SetForegroundWindow(hwnd)

            _log_startup_state(
                f"bring_to_front visible={window.isVisible()} minimized={window.isMinimized()} "
                f"active={window.isActiveWindow()} geometry={window.geometry().getRect()}"
            )
        except Exception:
            _log_startup_state("bring_to_front exception")

    QTimer.singleShot(0, _bring_to_front)
    QTimer.singleShot(180, _bring_to_front)
    QTimer.singleShot(500, _bring_to_front)
    QTimer.singleShot(900, _bring_to_front)

    sys.exit(app.exec_())


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--ai-smoke-test":
        sys.exit(_run_ai_smoke_test(sys.argv[2:]))
    main()
