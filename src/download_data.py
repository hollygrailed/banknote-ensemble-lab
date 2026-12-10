"""Загрузка набора данных для ЛР № 6 с официального сайта UCI.

Запуск из корня репозитория:
    python src/download_data.py --variant V6

Вариант 6: Banknote Authentication (UCI, id 267, лицензия CC BY 4.0).
Файл сохраняется в data/banknote_authentication.csv (в репозиторий не коммитится).
"""
import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

DATASETS = {
    "V6": {
        "name": "Banknote Authentication (UCI id 267)",
        "url": "https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip",
        "member": "data_banknote_authentication.txt",
        "columns": ["variance", "skewness", "curtosis", "entropy", "class"],
        "out": "banknote_authentication.csv",
    },
}


def download(variant: str, force: bool = False) -> Path:
    if variant not in DATASETS:
        sys.exit(f"Неизвестный вариант {variant}. Доступно: {', '.join(DATASETS)}")
    meta = DATASETS[variant]
    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / meta["out"]
    if out.exists() and not force:
        print(f"Файл уже есть: {out}")
        return out

    print(f"Скачиваю {meta['name']}:\n  {meta['url']}")
    with urllib.request.urlopen(meta["url"], timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        raw = zf.read(meta["member"]).decode("utf-8")

    # в исходном файле нет заголовка - добавляем имена столбцов
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    out.write_text(",".join(meta["columns"]) + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Сохранено {len(lines)} строк в {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Скачать датасет варианта ЛР № 6")
    parser.add_argument("--variant", default="V6", help="номер варианта, например V6")
    parser.add_argument("--force", action="store_true", help="перекачать, даже если файл уже есть")
    args = parser.parse_args()
    download(args.variant.upper(), force=args.force)
