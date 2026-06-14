from __future__ import annotations

from dataclasses import dataclass
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .datasets import FunctionSpec
from .numerical import IntegrationPlan, format_number, resolve_plan


PLOT_BG = "#fbf8f2"
FRAME = "#ddd2c2"
GRID = "#eadfce"
AXIS = "#8e8579"
TEXT = "#2e2923"
CURVE = "#b65436"
BAND = "#d9b56f"
MARKER = "#26667f"


@dataclass(frozen=True)
class ViewBox:
    x_min: float
    x_max: float
    y_min: float
    y_max: float


class PlotWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumWidth(640)
        self.setMinimumHeight(520)
        self._message = "Выберите функцию и задайте пределы интегрирования."
        self._function: FunctionSpec | None = None
        self._a = 0.0
        self._b = 1.0
        self._plan: IntegrationPlan | None = None

    def show_message(self, message: str) -> None:
        self._message = message
        self._function = None
        self._plan = None
        self.update()

    def show_function(self, function: FunctionSpec, a: float, b: float) -> None:
        self._function = function
        self._a = a
        self._b = b
        try:
            self._plan = resolve_plan(function, a, b)
        except Exception:
            self._plan = None
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(PLOT_BG))

        outer = self.rect().adjusted(10, 10, -10, -10)
        painter.setPen(QPen(QColor(FRAME), 1))
        painter.drawRoundedRect(outer, 16, 16)

        if self._function is None:
            self._draw_message(painter, outer, self._message)
            return
        self._draw_function(painter, outer)

    def _draw_message(self, painter: QPainter, rect: QRectF, message: str) -> None:
        painter.setPen(QColor(TEXT))
        painter.setFont(QFont("SF Pro Display", 15))
        painter.drawText(
            rect.adjusted(60, 40, -60, -40),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            message,
        )

    def _draw_function(self, painter: QPainter, outer: QRectF) -> None:
        assert self._function is not None
        padding = max((self._b - self._a) * 0.12, 0.5)
        x_min = self._a - padding
        x_max = self._b + padding
        xs = [x_min + (x_max - x_min) * i / 900 for i in range(901)]
        ys = [self._safe_value(x) for x in xs]
        finite = [y for y in ys if math.isfinite(y)]
        if not finite:
            self._draw_message(painter, outer, "На выбранном интервале нет конечных значений функции.")
            return

        y_min = max(min(min(finite), 0.0), -1e4)
        y_max = min(max(max(finite), 0.0), 1e4)
        span = y_max - y_min or 1.0
        view = ViewBox(x_min, x_max, y_min - span * 0.12, y_max + span * 0.12)
        chart = outer.adjusted(64, 28, -28, -56)

        self._draw_grid(painter, chart, view)
        self._draw_axes(painter, chart, view)
        self._draw_interval(painter, chart, view)
        self._draw_curve(painter, chart, view, xs, ys)
        self._draw_singularities(painter, chart, view)

    def _draw_interval(self, painter: QPainter, rect: QRectF, view: ViewBox) -> None:
        left = self._to_canvas_x(rect, view, self._a)
        right = self._to_canvas_x(rect, view, self._b)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        color = QColor(BAND)
        color.setAlpha(42)
        painter.setBrush(color)
        painter.drawRect(QRectF(left, rect.top(), right - left, rect.height()))
        painter.restore()

    def _draw_singularities(self, painter: QPainter, rect: QRectF, view: ViewBox) -> None:
        if self._plan is None:
            return
        painter.save()
        painter.setPen(QPen(QColor(MARKER), 1.6, Qt.PenStyle.DashLine))
        painter.setFont(QFont("SF Pro Display", 10))
        for singularity in self._plan.singularities:
            x = self._to_canvas_x(rect, view, singularity.point)
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawText(QRectF(x + 6, rect.top() + 8, 170, 20), Qt.AlignmentFlag.AlignLeft, f"x = {format_number(singularity.point)}")
        painter.restore()

    def _safe_value(self, x: float) -> float:
        assert self._function is not None
        try:
            value = float(self._function.f(x))
        except Exception:
            return math.nan
        return value if math.isfinite(value) else math.nan

    def _draw_grid(self, painter: QPainter, rect: QRectF, view: ViewBox) -> None:
        painter.save()
        painter.setPen(QPen(QColor(GRID), 1))
        for i in range(9):
            x = rect.left() + rect.width() * i / 8
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        for i in range(7):
            y = rect.top() + rect.height() * i / 6
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setPen(QColor(TEXT))
        painter.setFont(QFont("Menlo", 10))
        for i in range(9):
            value = view.x_min + (view.x_max - view.x_min) * i / 8
            x = rect.left() + rect.width() * i / 8
            painter.drawText(QRectF(x - 40, rect.bottom() + 10, 80, 18), Qt.AlignmentFlag.AlignHCenter, self._short(value))
        for i in range(7):
            value = view.y_max - (view.y_max - view.y_min) * i / 6
            y = rect.top() + rect.height() * i / 6
            painter.drawText(QRectF(rect.left() - 60, y - 10, 52, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._short(value))
        painter.restore()

    def _draw_axes(self, painter: QPainter, rect: QRectF, view: ViewBox) -> None:
        painter.save()
        painter.setPen(QPen(QColor(AXIS), 2))
        if view.x_min <= 0.0 <= view.x_max:
            x0 = self._to_canvas_x(rect, view, 0.0)
            painter.drawLine(QPointF(x0, rect.top()), QPointF(x0, rect.bottom()))
        if view.y_min <= 0.0 <= view.y_max:
            y0 = self._to_canvas_y(rect, view, 0.0)
            painter.drawLine(QPointF(rect.left(), y0), QPointF(rect.right(), y0))
        painter.setPen(QColor(TEXT))
        painter.setFont(QFont("SF Pro Display", 12, QFont.Weight.Medium))
        painter.drawText(QRectF(rect.center().x() - 30, rect.bottom() + 28, 60, 18), Qt.AlignmentFlag.AlignCenter, "x")
        painter.drawText(QRectF(rect.left(), rect.top() - 24, 60, 18), Qt.AlignmentFlag.AlignLeft, "f(x)")
        painter.restore()

    def _draw_curve(self, painter: QPainter, rect: QRectF, view: ViewBox, xs: list[float], ys: list[float]) -> None:
        painter.save()
        painter.setPen(QPen(QColor(CURVE), 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        current: list[QPointF] = []
        previous_y: float | None = None
        for x, y in zip(xs, ys):
            valid = math.isfinite(y) and view.y_min <= y <= view.y_max
            if valid and previous_y is not None and abs(y - previous_y) > (view.y_max - view.y_min) * 0.45:
                valid = False
            if not valid:
                self._flush_path(painter, current)
                current = []
                previous_y = None
                continue
            current.append(QPointF(self._to_canvas_x(rect, view, x), self._to_canvas_y(rect, view, y)))
            previous_y = y
        self._flush_path(painter, current)
        painter.restore()

    def _flush_path(self, painter: QPainter, points: list[QPointF]) -> None:
        if len(points) < 2:
            return
        path = QPainterPath(points[0])
        for point in points[1:]:
            path.lineTo(point)
        painter.drawPath(path)

    def _to_canvas_x(self, rect: QRectF, view: ViewBox, x: float) -> float:
        return rect.left() + (x - view.x_min) / (view.x_max - view.x_min) * rect.width()

    def _to_canvas_y(self, rect: QRectF, view: ViewBox, y: float) -> float:
        return rect.bottom() - (y - view.y_min) / (view.y_max - view.y_min) * rect.height()

    def _short(self, value: float) -> str:
        if abs(value) >= 1000 or (0 < abs(value) < 0.001):
            return f"{value:.2e}"
        return f"{value:.4g}"
