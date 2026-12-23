# Автобиддинг при сокращении бюджета

Как изменится разница в ожидаемых кликах между Dual и TA-PID, если сократить бюджет кампании вдвое? Я проверила это на данных BAT VCG. Для сравнения также взяла ALM.

[Отчёт](report.pdf) · [Результаты на тестовой выборке](results/final/summary.csv)

## Как запустить

Команды рассчитаны на Python 3.12 или 3.13 в macOS или Linux. Запускайте их из корня проекта в активированном виртуальном окружении.

```bash
python -m pip install -r requirements-smoke.txt
test -d vendor/BAT || git clone https://github.com/avito-tech/bat-autobidding-benchmark.git vendor/BAT
git -C vendor/BAT checkout "$(cat configs/bat_revision.txt)"
mkdir -p data/raw/vcg
```

Скачайте [campaigns.csv и stats.csv](https://huggingface.co/datasets/AvitoTech/BAT/tree/cd15e02/vcg) в `data/raw/vcg/`.

Чтобы получить результаты ALM и TA-PID на train и validation, выполните эту команду.

```bash
python scripts/prepare_bat.py && python scripts/run_bat_baselines.py
```

Дальше можно повторить подбор параметров, оценку на test и дополнительные эксперименты на validation.

```bash
python scripts/tune_bat.py && python scripts/run_final.py && python scripts/check_robustness.py
python scripts/scale_validation.py && python scripts/feedback_validation.py
```

Состав выборок сохранён в [configs/splits.csv](configs/splits.csv), результаты — в [results/](results/).
