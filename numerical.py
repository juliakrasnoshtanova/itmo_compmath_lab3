from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import math
from typing import Callable

from .datasets import FunctionSpec


ZERO_EPS = 1e-12
ANALYSIS_SAMPLES = 2048
INITIAL_PARTITIONS = 4
MAX_REFINEMENTS = 42
POWER_CONVERGENT_THRESHOLD = 0.98


FormulaFn = Callable[[FunctionSpec, float, float, int], float]


@dataclass(frozen=True)
class MethodSpec:
    key: str
    title: str
    order: int
    formula: FormulaFn


@dataclass(frozen=True)
class Singularity:
    point: float
    left_boundary: bool
    right_boundary: bool
    left_power: float
    right_power: float


@dataclass(frozen=True)
class Segment:
    left: float
    right: float
    left_singularity_index: int | None = None
    right_singularity_index: int | None = None


@dataclass(frozen=True)
class IntegrationPlan:
    exact: float
    note: str
    segments: tuple[Segment, ...]
    singularities: tuple[Singularity, ...]

    @property
    def is_improper(self) -> bool:
        return bool(self.singularities)

    @property
    def has_regular_segments(self) -> bool:
        return any(segment.right - segment.left > ZERO_EPS for segment in self.segments)


@dataclass(frozen=True)
class IntegrationResult:
    method: MethodSpec
    approximate: float
    exact: float
    absolute_error: float
    relative_error: float
    previous_approximation: float
    runge_estimate: float
    step: float
    partitions: int
    converged: bool
    note: str
    rounded_to_eps: str


@dataclass(frozen=True)
class ComputationStudy:
    lines: tuple[str, ...]


def parse_float_token(text: str, label: str) -> float:
    trimmed = "" if text is None else text.strip()
    if not trimmed:
        raise ValueError(f"Не заполнено поле \"{label}\".")
    normalized = trimmed.replace(",", ".")
    try:
        value = float(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Некорректное число в поле \"{label}\": {trimmed}. Используйте число с точкой или запятой."
        ) from exc
    ensure_finite(value, label)
    return value


def ensure_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"Значение \"{name}\" выходит за допустимый диапазон.")


def format_number(value: float) -> str:
    if math.isnan(value):
        return "-"
    if value == 0.0:
        return "0"
    decimal = Decimal(str(value)).normalize()
    return format(decimal, "f")


def decimal_scale_for_tolerance(eps: float) -> int:
    ensure_finite(eps, "eps")
    if eps <= 0.0:
        raise ValueError("Точность eps должна быть больше 0.")
    try:
        decimal = Decimal(str(eps)).normalize()
    except InvalidOperation as exc:
        raise ValueError("Некорректная точность eps.") from exc
    return max(0, -decimal.as_tuple().exponent)


def format_rounded_to_tolerance(value: float, eps: float) -> str:
    scale = decimal_scale_for_tolerance(eps)
    quant = Decimal("1").scaleb(-scale)
    return format(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP), "f")


def validate_input(function: FunctionSpec, a: float, b: float, eps: float) -> IntegrationPlan:
    if a >= b:
        raise ValueError("Левая граница интегрирования должна быть меньше правой.")
    if eps <= 0.0:
        raise ValueError("Точность eps должна быть больше 0.")
    return resolve_plan(function, a, b)


def left_rectangles(function: FunctionSpec, a: float, b: float, n: int) -> float:
    h = (b - a) / n
    return h * sum(_checked_value(function, a + i * h, "f(x_i)") for i in range(n))


def right_rectangles(function: FunctionSpec, a: float, b: float, n: int) -> float:
    h = (b - a) / n
    return h * sum(_checked_value(function, a + i * h, "f(x_i)") for i in range(1, n + 1))


def midpoint_rectangles(function: FunctionSpec, a: float, b: float, n: int) -> float:
    h = (b - a) / n
    return h * sum(_checked_value(function, a + (i + 0.5) * h, "f(x_i+1/2)") for i in range(n))


def trapezoid(function: FunctionSpec, a: float, b: float, n: int) -> float:
    h = (b - a) / n
    total = 0.5 * (_checked_value(function, a, "f(a)") + _checked_value(function, b, "f(b)"))
    total += sum(_checked_value(function, a + i * h, "f(x_i)") for i in range(1, n))
    return total * h


def simpson(function: FunctionSpec, a: float, b: float, n: int) -> float:
    if n % 2 != 0:
        raise ValueError("Для формулы Симпсона число разбиений должно быть четным.")
    h = (b - a) / n
    total = _checked_value(function, a, "f(a)") + _checked_value(function, b, "f(b)")
    for i in range(1, n):
        total += (4.0 if i % 2 else 2.0) * _checked_value(function, a + i * h, "f(x_i)")
    return total * h / 3.0


METHODS: tuple[MethodSpec, ...] = (
    MethodSpec("left", "Метод левых прямоугольников", 1, left_rectangles),
    MethodSpec("right", "Метод правых прямоугольников", 1, right_rectangles),
    MethodSpec("midpoint", "Метод средних прямоугольников", 2, midpoint_rectangles),
    MethodSpec("trapezoid", "Метод трапеций", 2, trapezoid),
    MethodSpec("simpson", "Метод Симпсона", 4, simpson),
)


def method_by_key(key: str) -> MethodSpec:
    for method in METHODS:
        if method.key == key:
            return method
    raise ValueError(f"Неизвестный метод: {key}.")


def solve(function: FunctionSpec, method: MethodSpec, a: float, b: float, eps: float) -> IntegrationResult:
    plan = validate_input(function, a, b, eps)
    if not plan.has_regular_segments:
        raise ValueError("Интервал интегрирования вырождается после исключения точки разрыва.")
    if not plan.is_improper and len(plan.segments) == 1:
        segment = plan.segments[0]
        computation = _solve_regular(function, segment.left, segment.right, eps, method)
    else:
        computation = _solve_improper(function, plan, eps, method)

    approximate, previous, runge_estimate, step, partitions, converged = computation
    if math.isnan(plan.exact):
        absolute_error = math.nan
        relative_error = math.nan
    else:
        absolute_error = abs(plan.exact - approximate)
        relative_error = math.nan if abs(plan.exact) <= ZERO_EPS else absolute_error / abs(plan.exact)

    return IntegrationResult(
        method=method,
        approximate=approximate,
        exact=plan.exact,
        absolute_error=absolute_error,
        relative_error=relative_error,
        previous_approximation=previous,
        runge_estimate=runge_estimate,
        step=step,
        partitions=partitions,
        converged=converged,
        note=plan.note,
        rounded_to_eps=format_rounded_to_tolerance(approximate, eps),
    )


def resolve_plan(function: FunctionSpec, a: float, b: float) -> IntegrationPlan:
    singular_points = _singular_points(function, a, b)
    singularities = _classify_singularities(function, a, b, singular_points)
    segments = _build_segments(a, b, singularities)
    _ensure_finite_on_segments(function, segments)
    exact = _compute_exact(function, a, b)
    return IntegrationPlan(exact, _build_note(a, b, singularities), tuple(segments), tuple(singularities))


def build_computation_study(function: FunctionSpec, a: float, b: float) -> ComputationStudy:
    exact = function.exact_integral(a, b) if function.exact_integral is not None else math.nan
    nc = newton_cotes_order_six(function, a, b)
    midpoint = midpoint_rectangles(function, a, b, 10)
    trap = trapezoid(function, a, b, 10)
    simp = simpson(function, a, b, 10)
    lines = [
        f"Функция: f(x) = {function.expression}",
        f"Первообразная: F(x) = {function.primitive}",
        f"Точное значение: F({format_number(b)}) - F({format_number(a)}) = {format_number(exact)}",
        "Формула Ньютона-Котеса при n = 6:",
        _weighted_sum_line(a, b, (41, 216, 27, 272, 27, 216, 41), 840),
        f"I_NC6 = {format_number(nc)}, абсолютная ошибка = {format_number(abs(exact - nc))}",
        "Формула средних прямоугольников при n = 10:",
        f"I_mid = h * sum(f(a + (i + 1/2)h)) = {format_number(midpoint)}, относительная ошибка = {_relative_error_text(exact, midpoint)}",
        "Формула трапеций при n = 10:",
        f"I_tr = h * (0.5f(a) + sum(f(x_i)) + 0.5f(b)) = {format_number(trap)}, относительная ошибка = {_relative_error_text(exact, trap)}",
        "Формула Симпсона при n = 10:",
        f"I_s = h/3 * (f(a) + 4sum(f(x_odd)) + 2sum(f(x_even)) + f(b)) = {format_number(simp)}, относительная ошибка = {_relative_error_text(exact, simp)}",
    ]
    return ComputationStudy(tuple(lines))


def newton_cotes_order_six(function: FunctionSpec, a: float, b: float) -> float:
    weights = (41, 216, 27, 272, 27, 216, 41)
    h = (b - a) / 6.0
    return (b - a) / 840.0 * sum(weights[i] * _checked_value(function, a + i * h, f"f(x_{i})") for i in range(7))


def _weighted_sum_line(a: float, b: float, weights: tuple[int, ...], denominator: int) -> str:
    h = (b - a) / (len(weights) - 1)
    parts = []
    for i, weight in enumerate(weights):
        x = a + i * h
        parts.append(f"{weight}*f({format_number(x)})")
    return f"I_NC6 = (b-a)/{denominator} * ({' + '.join(parts)})"


def _relative_error_text(exact: float, approximate: float) -> str:
    if abs(exact) <= ZERO_EPS:
        return "-"
    return format_number(abs(exact - approximate) / abs(exact))


def _checked_value(function: FunctionSpec, x: float, label: str) -> float:
    try:
        value = function.f(x)
    except Exception as exc:
        raise ValueError(f"Не удалось вычислить {label} при x = {format_number(x)}.") from exc
    ensure_finite(value, label)
    return float(value)


def _safe_value(function: FunctionSpec, x: float) -> float:
    try:
        return float(function.f(x))
    except Exception:
        return math.nan


def _compute_exact(function: FunctionSpec, a: float, b: float) -> float:
    if function.exact_integral is None or not function.exact_value_known:
        return math.nan
    try:
        value = function.exact_integral(a, b)
    except Exception as exc:
        raise ValueError("Интеграл не существует") from exc
    ensure_finite(value, "I")
    return value


def _singular_points(function: FunctionSpec, a: float, b: float) -> list[float]:
    points: list[float] = []
    if not math.isfinite(_safe_value(function, a)):
        points.append(a)
    if not math.isfinite(_safe_value(function, b)):
        points.append(b)
    points.extend(_auto_detect_singularities(function, a, b))
    points = sorted(points)
    collapsed: list[float] = []
    for point in points:
        if not collapsed or abs(point - collapsed[-1]) > _dedup_tolerance(a, b):
            if a - _dedup_tolerance(a, b) <= point <= b + _dedup_tolerance(a, b):
                collapsed.append(_snap_near_boundary(point, a, b))
    return collapsed


def _auto_detect_singularities(function: FunctionSpec, a: float, b: float) -> list[float]:
    step = (b - a) / ANALYSIS_SAMPLES
    xs = [a + i * step for i in range(ANALYSIS_SAMPLES + 1)]
    values = [_safe_value(function, x) for x in xs]
    finite_abs = sorted(abs(v) for v in values if math.isfinite(v))
    typical = finite_abs[len(finite_abs) // 2] if finite_abs else 1.0
    threshold = max(8.0, typical * 12.0)
    priority_candidates: list[float] = []
    secondary_candidates: list[float] = []
    for i in range(1, len(xs)):
        left = values[i - 1]
        right = values[i]
        if not math.isfinite(left):
            priority_candidates.append(xs[i - 1])
        if not math.isfinite(right):
            priority_candidates.append(xs[i])
        if math.isfinite(left) and math.isfinite(right):
            if left * right < 0.0 and min(abs(left), abs(right)) > 8.0:
                priority_candidates.append((xs[i - 1] + xs[i]) / 2.0)
            if min(abs(left), abs(right)) > threshold:
                secondary_candidates.append((xs[i - 1] + xs[i]) / 2.0)
    refined: list[float] = []
    candidates = _limited_candidates(priority_candidates, 12)
    if not candidates:
        candidates = _limited_candidates(secondary_candidates, 12)
    for candidate in candidates:
        point = _refine_singularity(function, a, b, candidate)
        if _confirms_singularity(function, a, b, point):
            refined.append(point)
    return refined


def _limited_candidates(candidates: list[float], limit: int) -> list[float]:
    limited: list[float] = []
    for candidate in candidates:
        if all(abs(candidate - existing) > ZERO_EPS for existing in limited):
            limited.append(candidate)
            if len(limited) == limit:
                break
    return limited


def _refine_singularity(function: FunctionSpec, a: float, b: float, seed: float) -> float:
    for candidate in (seed, 0.0, round(seed), math.floor(seed), math.ceil(seed)):
        if a <= candidate <= b and not math.isfinite(_safe_value(function, candidate)):
            return float(candidate)
    left = max(a, seed - (b - a) / ANALYSIS_SAMPLES)
    right = min(b, seed + (b - a) / ANALYSIS_SAMPLES)
    best = seed
    best_score = abs(_safe_value(function, seed)) if math.isfinite(_safe_value(function, seed)) else math.inf
    for _ in range(5):
        for i in range(65):
            x = left + (right - left) * i / 64.0
            value = _safe_value(function, x)
            score = abs(value) if math.isfinite(value) else math.inf
            if score > best_score:
                best = x
                best_score = score
        width = (right - left) / 6.0
        left = max(a, best - width)
        right = min(b, best + width)
    return best


def _confirms_singularity(function: FunctionSpec, a: float, b: float, point: float) -> bool:
    tol = _boundary_tolerance(a, b)
    if abs(point - a) <= tol:
        return not math.isfinite(_safe_value(function, a))
    if abs(point - b) <= tol:
        return not math.isfinite(_safe_value(function, b))
    if not math.isfinite(_safe_value(function, point)):
        return True
    left = _growth_strong(function, point, a, -1.0) if point > a + ZERO_EPS else False
    right = _growth_strong(function, point, b, 1.0) if point < b - ZERO_EPS else False
    return left and right


def _growth_strong(function: FunctionSpec, point: float, boundary: float, direction: float) -> bool:
    max_distance = point - boundary if direction < 0.0 else boundary - point
    if max_distance <= ZERO_EPS:
        return False
    votes = 0
    usable = 0
    base = max_distance / 8.0
    for i in range(6):
        far = base / (2.0**i)
        near = far / 2.0
        if near <= ZERO_EPS or far >= max_distance:
            continue
        far_v = _safe_value(function, point + direction * far)
        near_v = _safe_value(function, point + direction * near)
        if not math.isfinite(far_v) or not math.isfinite(near_v):
            return True
        if abs(far_v) <= ZERO_EPS or abs(near_v) <= ZERO_EPS:
            continue
        usable += 1
        if abs(near_v) / abs(far_v) > 1.16:
            votes += 1
    return usable >= 2 and votes >= 2


def _classify_singularities(function: FunctionSpec, a: float, b: float, points: list[float]) -> list[Singularity]:
    singularities: list[Singularity] = []
    tol = _boundary_tolerance(a, b)
    for index, point in enumerate(points):
        previous_cut = a if index == 0 else points[index - 1]
        next_cut = b if index + 1 == len(points) else points[index + 1]
        at_left = abs(point - a) <= tol
        at_right = abs(point - b) <= tol
        left_power = math.nan if at_left else _estimate_power(function, point, point - previous_cut, -1.0)
        right_power = math.nan if at_right else _estimate_power(function, point, next_cut - point, 1.0)
        if at_left:
            convergent = math.isfinite(right_power) and right_power < POWER_CONVERGENT_THRESHOLD
        elif at_right:
            convergent = math.isfinite(left_power) and left_power < POWER_CONVERGENT_THRESHOLD
        else:
            convergent = (
                math.isfinite(left_power)
                and math.isfinite(right_power)
                and left_power < POWER_CONVERGENT_THRESHOLD
                and right_power < POWER_CONVERGENT_THRESHOLD
            )
        if not convergent:
            raise ValueError("Интеграл не существует")
        singularities.append(Singularity(point, at_left, at_right, left_power, right_power))
    return singularities


def _build_segments(a: float, b: float, singularities: list[Singularity]) -> list[Segment]:
    segments: list[Segment] = []
    cursor = a
    open_left: int | None = None
    for index, singularity in enumerate(singularities):
        if singularity.point - cursor > ZERO_EPS:
            segments.append(Segment(cursor, singularity.point, open_left, index))
        cursor = singularity.point
        open_left = index
    if b - cursor > ZERO_EPS:
        segments.append(Segment(cursor, b, open_left, None))
    return segments


def _ensure_finite_on_segments(function: FunctionSpec, segments: list[Segment]) -> None:
    for segment in segments:
        if segment.right - segment.left <= ZERO_EPS:
            raise ValueError("Интервал интегрирования вырождается после исключения точки разрыва.")
        left_index = 1 if segment.left_singularity_index is not None else 0
        right_index = ANALYSIS_SAMPLES - 1 if segment.right_singularity_index is not None else ANALYSIS_SAMPLES
        for i in range(left_index, right_index + 1):
            x = segment.left + (segment.right - segment.left) * i / ANALYSIS_SAMPLES
            value = _safe_value(function, x)
            if not math.isfinite(value):
                raise ValueError("Функция не определена на выбранном интервале. Проверьте границы интегрирования.")


def _build_note(a: float, b: float, singularities: list[Singularity]) -> str:
    if not singularities:
        return "Разрывов на выбранном интервале нет."
    parts: list[str] = []
    for singularity in singularities:
        if singularity.left_boundary:
            label = f"a = {format_number(a)}"
        elif singularity.right_boundary:
            label = f"b = {format_number(b)}"
        else:
            label = f"x = {format_number(singularity.point)}"
        parts.append(f"{label} (сходящийся несобственный интеграл)")
    return "Обнаружены точки разрыва: " + "; ".join(parts) + ". Интеграл вычисляется по частям."


def _estimate_power(function: FunctionSpec, point: float, max_distance: float, direction: float) -> float:
    distance = min(max_distance / 64.0, 0.05)
    distance = max(distance, max(max_distance * 1e-6, 1e-6))
    logs: list[float] = []
    for i in range(11, -1, -1):
        d1 = distance / (2.0**i)
        d2 = d1 / 2.0
        if d2 <= ZERO_EPS or d1 >= max_distance:
            continue
        v1 = _safe_value(function, point + direction * d1)
        v2 = _safe_value(function, point + direction * d2)
        if not math.isfinite(v1) or not math.isfinite(v2) or abs(v1) <= ZERO_EPS or abs(v2) <= ZERO_EPS:
            continue
        logs.append(math.log(abs(v2 / v1)) / math.log(d1 / d2))
        if len(logs) == 4:
            break
    if not logs:
        return math.nan
    return max(0.0, sum(logs) / len(logs))


def _solve_improper(function: FunctionSpec, plan: IntegrationPlan, eps: float, method: MethodSpec):
    total = None
    part_eps = eps / max(1, len(plan.segments))
    for segment in plan.segments:
        part = _solve_segment(function, plan, segment, part_eps, method)
        total = _combine(total, part)
    return total or (0.0, 0.0, 0.0, math.nan, 0, True)


def _solve_segment(function: FunctionSpec, plan: IntegrationPlan, segment: Segment, eps: float, method: MethodSpec):
    left_s = plan.singularities[segment.left_singularity_index] if segment.left_singularity_index is not None else None
    right_s = plan.singularities[segment.right_singularity_index] if segment.right_singularity_index is not None else None
    if segment.right - segment.left <= ZERO_EPS:
        return None
    if left_s is not None and right_s is not None:
        mid = (segment.left + segment.right) / 2.0
        left = _solve_regularized_endpoint(function, segment.left, mid, left_s.right_power, True, eps / 2.0, method)
        right = _solve_regularized_endpoint(function, mid, segment.right, right_s.left_power, False, eps / 2.0, method)
        return _combine(left, right)
    if left_s is not None:
        return _solve_regularized_endpoint(function, segment.left, segment.right, left_s.right_power, True, eps, method)
    if right_s is not None:
        return _solve_regularized_endpoint(function, segment.left, segment.right, right_s.left_power, False, eps, method)
    return _solve_regular(function, segment.left, segment.right, eps, method)


def _solve_regularized_endpoint(
    function: FunctionSpec,
    a: float,
    b: float,
    power: float,
    left_boundary: bool,
    eps: float,
    method: MethodSpec,
):
    q = _regularization_degree(power)
    length = b - a
    upper = length ** (1.0 / q)
    min_offset = min(length * 0.25, max(length * 1e-9, max(abs(a), abs(b), 1.0) * 1e-14, 1e-15))
    min_t = min_offset ** (1.0 / q)

    def transformed(t: float) -> float:
        s = max(t, min_t)
        x = a + s**q if left_boundary else b - s**q
        return function.f(x) * q * s ** (q - 1)

    tech = FunctionSpec(
        key="technical",
        title="technical",
        expression="regularized",
        primitive="",
        f=transformed,
        exact_integral=None,
        default_interval=(0.0, upper),
        exact_value_known=False,
    )
    return _solve_regular(tech, 0.0, upper, eps, method)


def _regularization_degree(power: float) -> int:
    safe_power = min(max(power if math.isfinite(power) else 0.0, 0.0), 0.95)
    return max(2, math.ceil(1.2 / (1.0 - safe_power)))


def _solve_regular(function: FunctionSpec, a: float, b: float, eps: float, method: MethodSpec):
    n = INITIAL_PARTITIONS
    coarse = method.formula(function, a, b, n)
    current = coarse
    previous = coarse
    runge = math.inf
    refinements = 0
    converged = False
    while refinements < MAX_REFINEMENTS:
        next_n = n * 2
        current = method.formula(function, a, b, next_n)
        runge = abs(current - coarse) / (2.0**method.order - 1.0)
        previous = coarse
        refinements += 1
        n = next_n
        if runge <= eps:
            converged = True
            break
        coarse = current
    return current, previous, runge, (b - a) / n, n, converged


def _combine(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return (
        left[0] + right[0],
        left[1] + right[1],
        max(left[2], right[2]),
        right[3] if math.isnan(left[3]) else left[3] if math.isnan(right[3]) else min(left[3], right[3]),
        left[4] + right[4],
        left[5] and right[5],
    )


def _snap_near_boundary(point: float, a: float, b: float) -> float:
    tol = _boundary_tolerance(a, b)
    if abs(point - a) <= tol:
        return a
    if abs(point - b) <= tol:
        return b
    if abs(point) <= tol:
        return 0.0
    rounded = round(point)
    if abs(point - rounded) <= tol:
        return float(rounded)
    return point


def _boundary_tolerance(a: float, b: float) -> float:
    return max((b - a) / ANALYSIS_SAMPLES, 1e-9)


def _dedup_tolerance(a: float, b: float) -> float:
    return max(96.0 * (b - a) / ANALYSIS_SAMPLES, 1e-7)
