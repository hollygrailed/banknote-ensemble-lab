# Данные

Вариант 6 – **Banknote Authentication** (UCI Machine Learning Repository, id 267).
Официальная страница: https://archive.ics.uci.edu/dataset/267/banknote+authentication
Лицензия: CC BY 4.0.

Файл в репозиторий не коммитится (см. `.gitignore`). Скачать его можно командой из корня репозитория:

```bash
python src/download_data.py --variant V6
```

Скрипт скачивает архив с UCI и сохраняет `data/banknote_authentication.csv` с заголовком.

Описание: 1 372 изображения банкнот (после удаления 24 дубликатов – 1 348); признаки вейвлет-преобразованного изображения:
`variance` (дисперсия), `skewness` (асимметрия), `curtosis` (эксцесс), `entropy` (энтропия изображения);
целевая переменная `class` (0 – подлинная, 1 – поддельная).
