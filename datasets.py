from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Callable


UnaryFn = Callable[[float], float]
ExactIntegralFn = Callable[[float, float], float]


@dataclass(frozen=True)
class FunctionSpec:
    key: str
    title: str
    expression: str
    primitive: str
    f: UnaryFn
    exact_integral: ExactIntegralFn | None
    default_interval: tuple[float, float]
    exact_value_known: bool = True


def _variant4_exact(a: float, b: float) -> float:
    def primitive(x: float) -> float:
        return -x**4 / 2.0 - 4.0 * x**3 / 3.0 + 4.0 * x**2 - 4.0 * x

    return primitive(b) - primitive(a)


def _sqrt_abs_exact(a: float, b: float) -> float:
    total = 0.0
    if a < 0.0:
        left = min(b, 0.0)
        total += 2.0 * (sqrt(abs(a)) - sqrt(abs(left)))
    if b > 0.0:
        right = max(a, 0.0)
        total += 2.0 * (sqrt(b) - sqrt(max(right, 0.0)))
    return total


FUNCTIONS: tuple[FunctionSpec, ...] = (
    FunctionSpec(
        key="variant4",
        title="Вариант 4",
        expression="-2x^3 - 4x^2 + 8x - 4",
        primitive="-x^4/2 - 4x^3/3 + 4x^2 - 4x",
        f=lambda x: -2.0 * x**3 - 4.0 * x**2 + 8.0 * x - 4.0,
        exact_integral=_variant4_exact,
        default_interval=(-3.0, -1.0),
    ),
    FunctionSpec(
        key="left_improper",
        title="Несобственный в точке a",
        expression="1 / sqrt(x)",
        primitive="2sqrt(x)",
        f=lambda x: 1.0 / sqrt(x),
        exact_integral=lambda a, b: 2.0 * sqrt(b) - 2.0 * sqrt(a),
        default_interval=(0.0, 4.0),
    ),
    FunctionSpec(
        key="right_improper",
        title="Несобственный в точке b",
        expression="1 / sqrt(1 - x)",
        primitive="-2sqrt(1 - x)",
        f=lambda x: 1.0 / sqrt(1.0 - x),
        exact_integral=lambda a, b: -2.0 * sqrt(1.0 - b) + 2.0 * sqrt(1.0 - a),
        default_interval=(0.0, 1.0),
    ),
    FunctionSpec(
        key="interior_improper",
        title="Разрыв внутри отрезка",
        expression="1 / sqrt(abs(x))",
        primitive="по частям: 2sqrt(abs(x))",
        f=lambda x: 1.0 / sqrt(abs(x)),
        exact_integral=_sqrt_abs_exact,
        default_interval=(-1.0, 4.0),
    ),
)


def function_by_key(key: str) -> FunctionSpec:
    for spec in FUNCTIONS:
        if spec.key == key:
            return spec
    raise ValueError(f"Неизвестная функция: {key}.")

