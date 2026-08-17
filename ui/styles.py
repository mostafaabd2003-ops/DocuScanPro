"""
styles.py
Commercial-style dark theme for a professional document scanner UI.
"""

DARK_STYLE = """
QWidget {
    background-color: #202124;
    color: #f1f3f5;
    font-family: "Segoe UI Variable Text", "Segoe UI", "Noto Sans";
    font-size: 13px;
}

QMainWindow {
    background-color: #1b1c1f;
}

QMenuBar {
    background-color: #1f2024;
    border-bottom: 1px solid #2c2e34;
}

QMenuBar::item {
    padding: 6px 10px;
    margin: 2px;
    border-radius: 5px;
}

QMenuBar::item:selected {
    background-color: #30333a;
}

QMenu {
    background-color: #25272d;
    border: 1px solid #373a42;
    border-radius: 8px;
    padding: 4px;
}

QMenu::item {
    padding: 7px 28px 7px 14px;
    border-radius: 6px;
}

QMenu::item:selected {
    background-color: #3b3f48;
    color: #ffffff;
}

QToolBar {
    background-color: #24262b;
    border-bottom: 1px solid #373a42;
    padding: 6px 10px;
    spacing: 8px;
}

QToolBar QToolButton {
    background-color: #2d3037;
    color: #f1f3f5;
    border: 1px solid #3b3f48;
    border-radius: 10px;
    padding: 7px 10px;
    min-width: 72px;
    font-size: 11px;
    font-weight: 600;
}

QToolBar QToolButton:hover {
    background-color: #383c45;
    border-color: #4b5160;
}

QToolBar QToolButton:checked {
    background-color: #0078d4;
    border-color: #2490e7;
}

QToolBar::separator {
    width: 1px;
    background: #3a3d45;
    margin: 4px 4px;
}

QStatusBar {
    background-color: #212329;
    border-top: 1px solid #32353d;
    color: #c7ccd1;
}

QComboBox {
    background-color: #2a2d34;
    border: 1px solid #3c404a;
    border-radius: 8px;
    color: #f1f3f5;
    padding: 5px 12px;
    min-width: 140px;
    font-weight: 600;
}

QComboBox:hover {
    border-color: #5a6375;
}

QComboBox QAbstractItemView {
    background-color: #23252b;
    border: 1px solid #3b3f48;
    selection-background-color: #0078d4;
    selection-color: #ffffff;
}

QPushButton {
    background-color: #2f333b;
    color: #f1f3f5;
    border: 1px solid #3c414b;
    border-radius: 8px;
    padding: 7px 12px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #3c414b;
}

QPushButton:pressed {
    background-color: #272a30;
}

QFrame {
    border: 1px solid #31353d;
}

QSplitter::handle {
    background: #2b2e34;
    width: 6px;
}

QSplitter::handle:hover {
    background: #4b5160;
}

QListWidget {
    background: #202329;
    border: 1px solid #343943;
    border-radius: 8px;
}

QListWidget::item {
    border-radius: 6px;
}

QListWidget::item:selected {
    background: #2f3d4f;
}

QToolTip {
    background: #2f333b;
    border: 1px solid #4b5160;
    color: #f5f7fa;
    padding: 4px 6px;
}

QWidget#sidebarNav {
    background-color: #16171a;
    border: 1px solid #2a2d33;
    border-radius: 12px;
}

QLabel#sideBrand {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #0078d4, stop:1 #005a9e);
    color: #ffffff;
    border-radius: 9px;
    font-weight: 700;
    font-size: 16px;
}

QPushButton#sideNavButton {
    text-align: center;
    background-color: #20232a;
    border: 1px solid #30343d;
    border-radius: 10px;
    color: #dde2e8;
    padding: 6px;
}

QPushButton#sideNavButton:hover {
    background-color: #2e3440;
    border-color: #4a5161;
}

QPushButton#sideNavButton:checked {
    background-color: #0078d4;
    border-color: #2490e7;
    color: #ffffff;
}

QWidget#welcomePanel {
    background: qradialgradient(cx:0.35, cy:0.2, radius:1.0,
        fx:0.35, fy:0.2,
        stop:0 #2a3342,
        stop:1 #121317);
    border: 1px solid #2a2d33;
    border-radius: 12px;
}

QFrame#welcomeCard {
    background-color: rgba(18, 22, 30, 0.88);
    border: 1px solid #374056;
    border-radius: 14px;
    min-width: 520px;
    max-width: 720px;
}

QLabel#welcomeTitle {
    color: #f8fbff;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 1px;
}

QLabel#welcomeSubtitle {
    color: #c7d1df;
    font-size: 14px;
    line-height: 1.4;
}

QLabel#welcomeTips {
    color: #92a1b7;
    font-size: 12px;
    padding-top: 4px;
}

QPushButton#welcomePrimaryButton {
    background-color: #0e7de6;
    color: #ffffff;
    border: 1px solid #3ba1ff;
    border-radius: 10px;
    padding: 10px 16px;
    font-weight: 700;
    min-height: 40px;
}

QPushButton#welcomePrimaryButton:hover {
    background-color: #1890ff;
}

QPushButton#welcomeSecondaryButton {
    background-color: #2c3240;
    color: #e6ebf2;
    border: 1px solid #445069;
    border-radius: 10px;
    padding: 10px 16px;
    font-weight: 700;
    min-height: 40px;
}

QPushButton#welcomeSecondaryButton:hover {
    background-color: #39445a;
}
"""
