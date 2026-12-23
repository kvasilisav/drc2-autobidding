# Автобиддинг при сокращении бюджета

Как изменится разница в ожидаемых кликах между Dual и TA-PID, если сократить бюджет кампании вдвое? Я проверила это на данных BAT VCG. Для сравнения также взяла ALM.

[Отчёт](report.pdf) · [Результаты на тестовой выборке](results/final/summary.csv)

## Как запустить

Команды рассчитаны на Python 3.12 или 3.13 в macOS или Linux. Запускайте их из корня проекта в активированном виртуальном окружении.

```bash
python -m pip install -r requirements.txt
test -d vendor/BAT || git clone https://github.com/avito-tech/bat-autobidding-benchmark.git vendor/BAT
git -C vendor/BAT checkout "$(cat configs/bat_revision.txt)"
mkdir -p data/raw/vcg
```

Скачайте [campaigns.csv и stats.csv](https://huggingface.co/datasets/AvitoTech/BAT/tree/cd15e02/vcg) в `data/raw/vcg/`.

Оба файла занимают около 2,53 ГБ. Скрипт подготовки проверит SHA-256 и соберёт почасовой кэш. Для первых результатов ALM и TA-PID на train и validation выполните команду ниже. При повторном запуске файлы результатов перезаписываются.

```bash
python scripts/prepare_bat.py && python scripts/run_bat_baselines.py
```

Дальше можно повторить подбор параметров, оценку на test и дополнительные эксперименты на validation.

```bash
python scripts/tune_bat.py && python scripts/run_final.py && python scripts/check_robustness.py
python scripts/scale_validation.py && python scripts/feedback_validation.py
```

Состав [выборок](configs/splits.csv) можно сверить с готовым кэшем командой `python scripts/prepare_bat.py --check`. [План сравнения](https://github.com/kvasilisav/drc2-autobidding/blob/9e18373/docs/bat-validation.md) я зафиксировала до итоговой оценки. Нормировку и обратную связь исследовала позже на validation.

## Повторный запуск

Проверка данных и диагностика нулевых расходов выполнены на macOS 15.6.1 (Apple Silicon), Python 3.13.3, NumPy 2.5.5, pandas 2.3.3 и Matplotlib 3.11.2.

При независимом повторе на Linux x86-64 с Python 3.12.14, NumPy 2.3.5 и pandas 2.2.3 основной результат Dual и TA-PID воспроизвёлся. У штатного ALM клики отличались более чем на 10⁻⁸ в 20 из 1 200 прогонов train, 4 из 400 на validation и 3 из 400 на test. В сравнении Dual с ALM среднее изменение разрыва составило −0,9670 вместо −0,9673 клика. Округление на границе ценовых бинов зависит от среды, но точная причина расхождений неизвестна. В [results/](results/) сохранены исходные прогоны.

Чтобы отдельно проверить клики при почти нулевом расходе, запустите `python scripts/check_zero_spend.py` после подготовки кэша. Скрипт повторяет настроенный TA-PID на тестовых кампаниях, сверяет итоги с сохранёнными прогонами и выводит доли по кампаниям и окнам.
