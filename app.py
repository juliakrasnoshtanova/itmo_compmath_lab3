from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, QTimer, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .datasets import FUNCTIONS, FunctionSpec, function_by_key
from .expression_parser import build_function_from_expression
from .numerical import (
    METHODS,
    IntegrationResult,
    format_number,
    method_by_key,
    parse_float_token,
    solve,
)
from .plotting import PlotWidget


APP_BG = "#f4efe4"
CARD_BG = "#fffaf0"
BORDER = "#d9cdbd"
TEXT = "#2e2923"
MUTED = "#665c52"
ACCENT = "#a5552d"
ACCENT_DARK = "#844220"
SUCCESS = "#1f6b43"
ERROR = "#a12828"
CUSTOM_FUNCTION_KEY = "custom"


def _set_app_font(widget: QWidget, size: int, weight: int = QFont.Weight.Normal) -> None:
    font = QFont("SF Pro Display", size, weight)
    if font.family() == ".AppleSystemUIFont":
        font = QFont()
        font.setPointSize(size)
        font.setWeight(weight)
    widget.setFont(font)


class Card(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title_label = QLabel(title)
        title_label.setObjectName("CardTitle")
        _set_app_font(title_label, 13, QFont.Weight.DemiBold)
        layout.addWidget(title_label)


class Sidebar(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("SidebarHost")
        self.scroll = QScrollArea()
        self.scroll.setObjectName("SidebarScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(12)
        self.content_layout.addStretch(1)
        self.scroll.setWidget(self.content)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.scroll)

    def add_card(self, title: str) -> Card:
        card = Card(title)
        self.content_layout.insertWidget(self.content_layout.count() - 1, card)
        return card


class Lab3Page(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.result: IntegrationResult | None = None
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(150)
        self.preview_timer.timeout.connect(self.refresh_preview)
        self._build()
        self._populate()
        self.refresh_preview()

    def _build(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(4)
        layout.addWidget(splitter)

        self.sidebar = Sidebar()
        self.sidebar.setMinimumWidth(390)
        self.sidebar.setMaximumWidth(460)
        splitter.addWidget(self.sidebar)

        self.plot = PlotWidget()
        splitter.addWidget(self.plot)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        setup_card = self.sidebar.add_card("Параметры интеграла")
        setup_layout = setup_card.layout()

        function_label = QLabel("Функция")
        function_label.setObjectName("HintLabel")
        setup_layout.addWidget(function_label)
        self.function_list = QListWidget()
        self._configure_selector_list(self.function_list)
        self.function_list.currentRowChanged.connect(self._on_function_changed)
        setup_layout.addWidget(self.function_list)

        self.custom_function_label = QLabel("Свое выражение f(x)")
        self.custom_function_label.setObjectName("HintLabel")
        setup_layout.addWidget(self.custom_function_label)
        self.custom_function_edit = QLineEdit("exp(-x^2)")
        self.custom_function_edit.setMinimumHeight(36)
        self.custom_function_edit.textEdited.connect(self._on_custom_expression_changed)
        setup_layout.addWidget(self.custom_function_edit)

        method_label = QLabel("Метод")
        method_label.setObjectName("HintLabel")
        setup_layout.addWidget(method_label)
        self.method_list = QListWidget()
        self._configure_selector_list(self.method_list)
        self.method_list.currentRowChanged.connect(self._on_method_changed)
        setup_layout.addWidget(self.method_list)

        self.hint_label = QLabel()
        self.hint_label.setObjectName("HintLabel")
        self.hint_label.setWordWrap(True)
        setup_layout.addWidget(self.hint_label)

        controls_card = self.sidebar.add_card("Численные параметры")
        controls_layout = QFormLayout()
        controls_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        controls_layout.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        controls_layout.setHorizontalSpacing(12)
        controls_layout.setVerticalSpacing(10)
        controls_card.layout().addLayout(controls_layout)

        self.a_edit = QLineEdit()
        self.b_edit = QLineEdit()
        self.eps_edit = QLineEdit("0,001")
        for edit in (self.a_edit, self.b_edit, self.eps_edit):
            edit.setMinimumHeight(36)
            edit.textEdited.connect(self._schedule_preview)
        controls_layout.addRow(self._form_label("Левая граница a"), self.a_edit)
        controls_layout.addRow(self._form_label("Правая граница b"), self.b_edit)
        controls_layout.addRow(self._form_label("Точность eps"), self.eps_edit)

        actions_card = self.sidebar.add_card("Действия")
        actions_layout = actions_card.layout()
        self.solve_button = QPushButton("Решить")
        self.solve_button.setObjectName("PrimaryButton")
        self.solve_button.clicked.connect(self.solve)
        actions_layout.addWidget(self.solve_button)

        self.save_button = QPushButton("Сохранить результат")
        self.save_button.clicked.connect(self.save)
        actions_layout.addWidget(self.save_button)

        self.status_label = QLabel("Готово к работе.")
        self.status_label.setObjectName("StatusLabel")
        self.status_label.setWordWrap(True)
        actions_layout.addWidget(self.status_label)

        result_card = self.sidebar.add_card("Результат")
        self.result_box = QTextEdit()
        self.result_box.setReadOnly(True)
        self.result_box.setMinimumHeight(340)
        _set_app_font(self.result_box, 11)
        self.result_box.setPlainText("Нажмите «Решить», чтобы вычислить интеграл.")
        result_card.layout().addWidget(self.result_box)

    def _populate(self) -> None:
        for spec in FUNCTIONS:
            item = QListWidgetItem(f"{spec.title}\n{spec.expression}")
            item.setData(Qt.ItemDataRole.UserRole, spec.key)
            item.setSizeHint(QSize(0, 60))
            self.function_list.addItem(item)
        custom_item = QListWidgetItem("Своя функция")
        custom_item.setData(Qt.ItemDataRole.UserRole, CUSTOM_FUNCTION_KEY)
        custom_item.setSizeHint(QSize(0, 44))
        self.function_list.addItem(custom_item)
        for method in METHODS:
            item = QListWidgetItem(method.title)
            item.setData(Qt.ItemDataRole.UserRole, method.key)
            item.setSizeHint(QSize(0, 44))
            self.method_list.addItem(item)

        self._lock_selector_height(self.function_list, self.function_list.count())
        self._lock_selector_height(self.method_list, self.method_list.count())
        self.function_list.setCurrentRow(0)
        self.method_list.setCurrentRow(4)

    def _current_function(self) -> FunctionSpec:
        item = self.function_list.currentItem()
        if item is None:
            raise ValueError("Не выбрана функция.")
        key = item.data(Qt.ItemDataRole.UserRole)
        if key == CUSTOM_FUNCTION_KEY:
            return self._build_custom_function()
        return function_by_key(str(key))

    def _build_custom_function(self) -> FunctionSpec:
        try:
            a = parse_float_token(self.a_edit.text(), "Левая граница a")
            b = parse_float_token(self.b_edit.text(), "Правая граница b")
        except ValueError:
            a, b = -2.0, 2.0
        return build_function_from_expression(self.custom_function_edit.text(), (a, b))

    def _current_method(self):
        item = self.method_list.currentItem()
        if item is None:
            raise ValueError("Не выбран метод.")
        return method_by_key(str(item.data(Qt.ItemDataRole.UserRole)))

    def _is_custom_function_selected(self) -> bool:
        item = self.function_list.currentItem()
        return item is not None and item.data(Qt.ItemDataRole.UserRole) == CUSTOM_FUNCTION_KEY

    def _on_custom_expression_changed(self) -> None:
        if self._is_custom_function_selected():
            self._update_hint()
            self._schedule_preview()

    def _on_function_changed(self, row: int) -> None:
        if row < 0:
            return
        if self._is_custom_function_selected():
            if not self.a_edit.text().strip():
                self.a_edit.setText("-2")
            if not self.b_edit.text().strip():
                self.b_edit.setText("2")
        else:
            spec = self._current_function()
            self.a_edit.setText(str(spec.default_interval[0]).replace(".", ","))
            self.b_edit.setText(str(spec.default_interval[1]).replace(".", ","))
        self._update_custom_visibility()
        self._update_hint()
        self.refresh_preview()

    def _on_method_changed(self, row: int) -> None:
        if row >= 0:
            self._update_hint()

    def _update_custom_visibility(self) -> None:
        visible = self._is_custom_function_selected()
        self.custom_function_label.setVisible(visible)
        self.custom_function_edit.setVisible(visible)

    def _update_hint(self) -> None:
        try:
            function = self._current_function()
            method = self._current_method()
            self.hint_label.setText(
                f"f(x) = {function.expression}\n"
                f"F(x) = {function.primitive}\n"
                f"Порядок метода для правила Рунге: p = {method.order}"
            )
        except ValueError as exc:
            self.hint_label.setText(str(exc))

    def _schedule_preview(self) -> None:
        self.preview_timer.start()

    def refresh_preview(self) -> None:
        try:
            function = self._current_function()
            a = parse_float_token(self.a_edit.text(), "Левая граница a")
            b = parse_float_token(self.b_edit.text(), "Правая граница b")
        except ValueError:
            self.plot.show_message("Введите корректную функцию и числовые границы интервала.")
            return
        if a >= b:
            self.plot.show_message("Для построения графика должно выполняться условие a < b.")
            return
        self.plot.show_function(function, a, b)

    def solve(self) -> None:
        try:
            function = self._current_function()
            method = self._current_method()
            a = parse_float_token(self.a_edit.text(), "Левая граница a")
            b = parse_float_token(self.b_edit.text(), "Правая граница b")
            eps = parse_float_token(self.eps_edit.text(), "Точность eps")
            result = solve(function, method, a, b, eps)
            self.result = result
            self.plot.show_function(function, a, b)
            self.result_box.setPlainText(self._format_result(function, a, b, eps, result))
            self._set_status(
                "Интеграл вычислен." if result.converged else "Достигнут предел уточнений до выполнения критерия Рунге.",
                success=result.converged,
            )
        except Exception as exc:
            self.result = None
            self.result_box.setPlainText(str(exc))
            self._set_status(str(exc), success=False)

    def save(self) -> None:
        if self.result is None:
            QMessageBox.information(self, "Нет данных", "Сначала получите решение, потом его можно сохранить.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранение результата",
            str(Path.cwd() / "laba3" / "result.txt"),
            "Текстовые файлы (*.txt);;Все файлы (*)",
        )
        if not path:
            return
        Path(path).write_text(self.result_box.toPlainText().strip() + "\n", encoding="utf-8")
        self._set_status(f"Результат сохранен в файл «{Path(path).name}».", success=True)

    def _format_result(
        self,
        function: FunctionSpec,
        a: float,
        b: float,
        eps: float,
        result: IntegrationResult,
    ) -> str:
        exact_text = format_number(result.exact)
        absolute_text = format_number(result.absolute_error)
        relative_text = format_number(result.relative_error)
        lines = [
            f"Функция: {function.expression}",
            f"Метод: {result.method.title}",
            f"Пределы интегрирования: [{format_number(a)}; {format_number(b)}]",
            f"Точность eps: {format_number(eps)}",
            "",
            f"Значение интеграла: {format_number(result.approximate)}",
            f"I округленное по eps: {result.rounded_to_eps}",
            f"Число разбиений n: {result.partitions}",
            f"Шаг h: {format_number(result.step)}",
            f"Предыдущее приближение: {format_number(result.previous_approximation)}",
            f"Оценка погрешности по правилу Рунге: {format_number(result.runge_estimate)}",
            f"Точное значение: {exact_text}",
            f"Абсолютная ошибка: {absolute_text}",
            f"Относительная ошибка: {relative_text}",
            f"Статус: {'сошлось' if result.converged else 'не сошлось'}",
            "",
            result.note,
        ]
        return "\n".join(lines)

    def _set_status(self, text: str, success: bool) -> None:
        color = SUCCESS if success else ERROR
        self.status_label.setStyleSheet(f"color: {color};")
        self.status_label.setText(text)

    @staticmethod
    def _configure_selector_list(widget: QListWidget) -> None:
        widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget.setUniformItemSizes(False)
        widget.setWrapping(False)
        widget.setWordWrap(True)
        widget.setTextElideMode(Qt.TextElideMode.ElideNone)
        widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    @staticmethod
    def _form_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("HintLabel")
        return label

    @staticmethod
    def _lock_selector_height(widget: QListWidget, rows: int) -> None:
        height = widget.frameWidth() * 2 + 2
        for index in range(rows):
            row_height = widget.sizeHintForRow(index)
            item_hint = widget.item(index).sizeHint().height()
            height += max(row_height, item_hint, 36)
        widget.setMinimumHeight(height)
        widget.setMaximumHeight(height)


class Lab3QtApp(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Лабораторная работа №3")
        self.resize(1180, 760)
        self.setMinimumSize(1060, 640)
        self.page = Lab3Page()
        self.setCentralWidget(self.page)
        self._apply_styles()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            f"""
            QMainWindow {{
                background: {APP_BG};
                color: {TEXT};
            }}
            #SidebarHost {{
                background: {APP_BG};
            }}
            #SidebarScroll {{
                background: {APP_BG};
                border: none;
            }}
            #Card {{
                background: {CARD_BG};
                border: 1px solid {BORDER};
                border-radius: 8px;
            }}
            #CardTitle {{
                color: {TEXT};
            }}
            #HintLabel, #StatusLabel {{
                color: {MUTED};
            }}
            QListWidget, QLineEdit, QTextEdit {{
                background: #fffdfa;
                border: 1px solid {BORDER};
                border-radius: 6px;
                color: {TEXT};
                selection-background-color: #efd7c8;
                selection-color: {TEXT};
            }}
            QListWidget::item {{
                padding: 8px;
                border-radius: 4px;
            }}
            QListWidget::item:selected {{
                background: #efd7c8;
            }}
            QPushButton {{
                min-height: 34px;
                border: 1px solid {BORDER};
                border-radius: 6px;
                background: #fffdfa;
                color: {TEXT};
                padding: 4px 12px;
            }}
            QPushButton:hover {{
                background: #f4e5d9;
            }}
            QPushButton#PrimaryButton {{
                background: {ACCENT};
                color: white;
                border-color: {ACCENT_DARK};
                font-weight: 600;
            }}
            QPushButton#PrimaryButton:hover {{
                background: {ACCENT_DARK};
            }}
            """
        )
