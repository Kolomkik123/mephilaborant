"""Восстановление формулы малых колебаний из разметки страницы PDF.

Текстовый слой уравнения хранит буквы в порядке шрифтов, а знак
корня нарисован линиями. Без подтверждения геометрии не делаем выводов.
"""
import re
from pathlib import Path

import pymupdf

from app.config import settings
from app.tools.formulas import Formula, symbols_of, usable


def _root_over(page, numerator, denominator):
    """Наклонная черта корня и горизонтальная линия над всей дробью."""
    for drawing in page.get_drawings():
        items = drawing["items"]
        for left, right in zip(items, items[1:]):
            if left[0] != "l" or right[0] != "l":
                continue
            start, corner = left[1:3]
            a, end = right[1:3]
            x, y, _, bottom = numerator
            height = bottom - y
            if (start.x < corner.x <= x and start.y - corner.y > height * .6
                    and abs(corner - a) < 1 and abs(end.y - a.y) < 1
                    and abs(a.y - y) < height * .35 and x - a.x < height
                    and denominator[2] - 1 <= end.x <= denominator[2] + height):
                return True
    return False


def period_equation(page, work):
    """Вернуть номер и уравнение только при совпадении строки с допустимой формой."""
    text = " ".join(page.get_text().lower().split())
    if not all(word in text for word in ("маятник", "период", "ускорение свободного падения")):
        return None
    spans = [(span["text"].strip(), span["bbox"]) for block in page.get_text("dict")["blocks"]
             for line in block.get("lines", []) for span in line["spans"] if span["text"].strip()]
    for number, box in spans:
        if not re.fullmatch(r"\(" + re.escape(work) + r"\.\d+\)", number):
            continue
        row = sorted(((s, b) for s, b in spans if b[0] < box[0] and abs(b[1] - box[1]) < 3),
                     key=lambda item: item[1][0])
        symbols = "".join(s for s, _ in row).rstrip(",.;")
        if symbols == "T=2πl/g" and len(row) >= 7:
            if [s for s, _ in row[:7]] != list(symbols) or not _root_over(page, row[4][1], row[6][1]):
                continue
        elif symbols != "T=2π√(l/g)":
            continue
        return f"{number} T = 2π√(l/g)"
    return None


def pendulum_formula(hits, work, question, measured, known, units, period):
    """Из T = 2π√(l/g) выразить g. В опыте t(N) период равен наклону k."""
    if not work or not period or period not in measured:
        return None
    available = set(measured) | set(known)
    length = "l" if "l" in available else "L"
    if length not in available or units.get(length) != "м" or units.get(period) != "с":
        return None
    if re.search(r"\b(?:найди|определи|вычисли|рассчитай)\s+(?:период|длин\w*|частот\w*|T\b)", question, re.I):
        return None
    size = next((v for v in ("R", "D") if length == "L" and v in available), None)
    if size and units.get(size) != "м":
        return None
    effective = {"R": "(L+R)", "D": "(L+D/2)"}.get(size, length)
    expression = f"4*pi**2*{effective}/{period}**2"
    if not usable(expression, measured, known):
        return None
    visited = set()
    for hit in hits:
        fragment = hit.fragment
        if fragment.work != work or (fragment.source, fragment.page) in visited:
            continue
        if not re.search(r"\(" + re.escape(work) + r"\.\d+\)", fragment.text):
            continue
        visited.add((fragment.source, fragment.page))
        if Path(fragment.source).name != fragment.source:
            continue
        path = settings.methodics_dir / (fragment.source + ".pdf")
        if not path.is_file():
            continue
        try:
            with pymupdf.open(path) as doc:
                if not 1 <= fragment.page <= len(doc):
                    continue
                page = doc[fragment.page - 1]
                equation = period_equation(page, work)
                if not equation:
                    continue
                text = " ".join(page.get_text().split())
        except (OSError, RuntimeError, ValueError):
            continue
        citation = fragment.citation
        if length == "L" and {"R", "D"} <= available:
            raise ValueError("Укажите либо радиус R, либо диаметр D шарика, или задайте полную длину l.")
        explanation = f"Для малых колебаний в методичке дана формула {equation} ({citation})."
        if period == "k":
            explanation += " В графике t(N) период T равен наклону k."
        if size:
            explanation += f" До центра шарика l = {effective}."
        elif length == "L":
            explanation += " Принял L за расстояние от подвеса до центра шарика. Если L — длина нити, добавьте R или D."
        names = symbols_of(expression)
        formula = Formula(quantity="g", expression=expression,
                          symbols=tuple(n for n in names if n in measured),
                          constants=tuple(n for n in names if n not in measured),
                          source=citation, quantity_name="Ускорение свободного падения",
                          quantity_name_source=citation, quantity_name_evidence=equation)
        return formula, explanation, {"citation": citation, "text": equation + "\n" + text}
    return None
