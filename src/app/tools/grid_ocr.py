"""Локальное распознавание печатных таблиц с прямоугольной сеткой."""
from io import BytesIO
import re

import numpy as np
from PIL import Image, ImageOps
import pymupdf

from app.team_search.config import MODEL_DIR


def _lines(counts):
    # Несколько соседних пикселей одной границы дают одну координату.
    indices = np.flatnonzero(counts > counts.max() * 0.65)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 2) + 1)
    return [round(run.mean()) for run in runs if run.size]


def read_grid(image: bytes) -> dict:
    """Распознать заголовок и все ячейки. Пропуски не заполняем."""
    data = MODEL_DIR.parent / "tessdata"
    if not (data / "eng.traineddata").is_file():
        raise ValueError("Нет данных OCR. Выполните python run.py search-ocr-model.")
    with Image.open(BytesIO(image)) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("Уменьшите фото до 20 мегапикселей.")
        gray = np.array(ImageOps.exif_transpose(source).convert("L"))
    ink = gray < 140
    xs, ys = _lines(ink.sum(axis=0)), _lines(ink.sum(axis=1))
    if (not 2 <= len(xs) <= 33 or not 3 <= len(ys) <= 502
            or min(np.diff(xs)) < 18 or min(np.diff(ys)) < 16):
        raise ValueError("Не вижу ровную сетку таблицы с заголовками.")
    # Tesseract пропускает блоки с рамками. Координаты сохраняем для
    # привязки слов к ячейкам, чтобы пропуск не смещал соседние числа.
    for x in xs:
        gray[:, max(0, x-4):x+5] = 255
    for y in ys:
        gray[max(0, y-4):y+5, :] = 255
    gray[gray > 180] = 255
    crop = Image.fromarray(gray[ys[0]:ys[-1], xs[0]:xs[-1]]).convert("RGB")
    pix = pymupdf.Pixmap(pymupdf.csRGB, crop.width, crop.height, crop.tobytes(), False)
    pix.set_dpi(170, 170)
    pdf = pix.pdfocr_tobytes(language="eng", tessdata=str(data))
    cells = [[[] for _ in xs[1:]] for _ in ys[1:]]
    with pymupdf.open("pdf", pdf) as doc:
        page = doc[0]
        for x0, y0, x1, y1, word, *_ in page.get_text("words", sort=True):
            x = xs[0] + (x0 + x1) * crop.width / (2 * page.rect.width)
            y = ys[0] + (y0 + y1) * crop.height / (2 * page.rect.height)
            i = int(np.searchsorted(ys, y)) - 1
            j = int(np.searchsorted(xs, x)) - 1
            cells[i][j].append(word)
    columns = {}
    for header, *values in zip(*cells):
        label = "".join(header)
        if not label or label in columns:
            raise ValueError("Не удалось различить заголовки столбцов.")
        if label.lower() in {"no", "no.", "№", "#"}:
            continue
        if not re.fullmatch(r"[a-zA-Z]\w*(?:[,(\[].+)?", label):
            raise ValueError("Не удалось прочитать обозначение столбца.")
        if any(len(cell) != 1 for cell in values):
            raise ValueError(f"В столбце {label} есть пустая или неоднозначная ячейка.")
        columns[label] = [cell[0] for cell in values]
    if not columns:
        raise ValueError("Нет столбцов измерений.")
    return {"columns": columns}
