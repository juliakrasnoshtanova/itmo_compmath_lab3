from __future__ import annotations

from dataclasses import dataclass

from .datasets import function_by_file_id
from .numerical import method_by_file_id, parse_float_token


CUSTOM_FUNCTION_FILE_KEY = "custom"


@dataclass(frozen=True)
class InputFileData:
    function_key: str
    method_key: str
    a: float
    b: float
    eps: float
    expression: str | None = None


def parse_integration_input(text: str) -> InputFileData:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Файл пуст.")

    tokens = lines[0].split()
    if len(tokens) != 5:
        raise ValueError("Ожидается 5 значений: functionId methodId a b eps.")

    function_id = _parse_int(tokens[0], "functionId")
    method_id = _parse_int(tokens[1], "methodId")
    a = parse_float_token(tokens[2], "a")
    b = parse_float_token(tokens[3], "b")
    eps = parse_float_token(tokens[4], "eps")
    method = method_by_file_id(method_id)

    if function_id == 0:
        expression = " ".join(lines[1:]).strip()
        if not expression:
            raise ValueError("Для пользовательской функции после первой строки нужно указать выражение.")
        return InputFileData(CUSTOM_FUNCTION_FILE_KEY, method.key, a, b, eps, expression)

    if lines[1:]:
        raise ValueError("Для встроенной функции в файле не должно быть лишних строк.")
    function = function_by_file_id(function_id)
    return InputFileData(function.key, method.key, a, b, eps)


def _parse_int(text: str, label: str) -> int:
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Некорректное целое значение в поле \"{label}\": {text}.") from exc

