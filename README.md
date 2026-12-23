# Управление ставками при ограниченном бюджете на данных BAT

Курсовой проект по аукционам и монетизации. Как меняется разница в ожидаемом числе кликов между двойственным алгоритмом и TA-PID, когда бюджет одной и той же рекламной кампании сокращается вдвое?

Исследование использует исторические данные VCG из BAT. Для каждой тестовой кампании планируются два прогона каждой политики с бюджетами B и B/2. Основное сравнение — двойственный алгоритм и TA-PID. ALM из BAT служит дополнительным ориентиром.

## Материалы

- [Обновлённый план и протокол эксперимента](docs/revised-plan.md)
- [Первоначальная заявка](proposal.pdf)
- [Зафиксированная версия кода BAT](configs/bat_revision.txt)
- [Бенчмарк BAT](https://github.com/avito-tech/bat-autobidding-benchmark)
- [Исходные таблицы VCG](https://huggingface.co/datasets/AvitoTech/BAT/tree/cd15e02/vcg)

## Воспроизведение

Рабочая среда — macOS или Linux, Python 3.12 или 3.13. Из корня проекта в активированном виртуальном окружении установите зависимости и получите код бенчмарка. Если BAT уже есть в vendor/BAT, пропустите клонирование.

```bash
python -m pip install -r requirements-smoke.txt
git clone https://github.com/avito-tech/bat-autobidding-benchmark.git vendor/BAT
git -C vendor/BAT checkout "$(cat configs/bat_revision.txt)"
```

Сохраните обе таблицы VCG из ссылки выше в data/raw/vcg под именами campaigns.csv и stats.csv. Контрольный запуск и подготовка выборок выполняются независимо.

```bash
python scripts/run_bat_smoke.py
python scripts/prepare_bat.py
python scripts/prepare_bat.py --check
```

- [Сверка ALM и TA-PID на одной кампании](docs/bat-smoke.md)
- [Отбор кампаний и диагностика на train](docs/bat-data.md)
- [Состав выборок](configs/splits.csv)
- [Почасовой профиль train](results/eda/train_hourly.png)

Подготовка создаёт локальный файл data/raw/vcg/selected_hours.csv.gz для последующих прогонов. Итоговое сравнение политик на test запланировано после фиксации настроек.
