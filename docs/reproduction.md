# Воспроизведение результатов

Команды выполняются из корня репозитория в Linux или WSL. Запускайте модули через `python -m`. Так Python видит все пакеты проекта. Оставьте проверки `assert` включёнными.

```bash
git clone https://github.com/FedorVisa/dreamerv4_tinywmcraft.git
cd dreamerv4_tinywmcraft
```

| Задача | Что понадобится |
|---|---|
| [Пересчитать опубликованные метрики](#проверка-на-cpu) | Python 3.12 и NumPy |
| [Сыграть 7 000 эпизодов и получить прогнозы](#финальная-оценка) | GPU и [финальные веса](checkpoints.md) |
| [Обучить модель и политику](#обучение-с-нуля) | GPU и [датасет](https://huggingface.co/datasets/maharishiva/tinywmcraft-v3) |
| [Повторить абляции](experiments.md) | Полный комплект весов или результаты собственного обучения, в зависимости от серии |

## Проверка на CPU

Установите NumPy в выбранное окружение. Веса, JAX и датасет не нужны.

```bash
python -m tools.check_repository
python -m tools.check_results --bootstrap
python -m tools.check_prefixes
```

`tools.check_repository` проверяет импорты, документацию, конфигурации и контрольные суммы. `tools.check_results` восстанавливает оценки по записям эпизодов и повторяет бутстрэп. Без `--bootstrap` проверка быстрее. `tools.check_prefixes` сверяет [прогнозы на каждом горизонте](../checks/forecast-prefixes.npz) с итоговыми таблицами. Экспорт этих данных требует исходных траекторий и не перезаписывает готовый файл.

### Версии кода

В [исходном коммите](https://github.com/FedorVisa/dreamerv4_tinywmcraft/tree/c6625d9c6dc363bb6e8e5cb18ddae1cdfa67a30e) скрипты лежали в корне. После переноса в пакеты изменились импорты и контрольные суммы кода. [Таблица SHA-256](../checks/source-layout.json) хранит обе версии. Проверка сверяет исходные суммы с протоколами, а текущие с файлами пакетов. Для новых запусков программа записывает фактические пути и хеши. Не продолжайте старый запуск под другой версией кода.

## Финальная оценка

Рабочая конфигурация включала WSL, Python 3.12.3, JAX 0.10.1 с CUDA 13, Craftax 1.5.0 и RTX 5070 с 12 ГБ памяти. [Версии зависимостей](../checks/wsl-requirements.freeze.txt) и [настройки uv](../pyproject.toml) приведены в репозитории. Для видео нужны FFmpeg с libx264 и ffprobe в `PATH`.

Используйте отдельную копию проекта. Скрипты обновляют таблицы, графики и видео. Сначала [скачайте и распакуйте веса](checkpoints.md#установка). Для оценки достаточно `weights-final.zip`. Данные обучения и кэш не требуются.

```bash
uv sync --python 3.12 --extra cuda --extra diagnostics
source .venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
python -m tools.checkpoints --group final --restore
python -m evaluation.final_protocol
python -m evaluation.final_evaluate
python -m evaluation.final_forecast
python -m evaluation.final_verify
python -m evaluation.final_statistics
python -m tools.check_forecasts
python -m evaluation.final_videos
python -m evaluation.final_tables
python -m evaluation.final_figures
```

1. [Регистрация](../evaluation/final_protocol.py) фиксирует [параметры](../configs/evaluation/final.json), список миров, исходники и веса. Для сравнения сохранены [первый протокол](../results/final/protocol.json) и [его SHA-256](../results/final/protocol.sha256).
2. [Оценка в Craftax](../evaluation/final_evaluate.py) сохраняет 25 файлов по 40 эпизодов для каждой политики. [Прогноз](../evaluation/final_forecast.py) использует первые 200 миров и сохраняет по 20 файлов на режим и политику.
3. [Проверка](../evaluation/final_verify.py) сверяет контрольные суммы, маски и награды, воспроизводит действия через `step_env` и готовит кадры для [видео](../evaluation/final_videos.py).
4. [Статистика](../evaluation/final_statistics.py) считает метрики и интервалы. [Отдельная проверка](../tools/check_forecasts.py) пересчитывает прогнозы до усреднения. [Таблицы](../evaluation/final_tables.py) объединяют их с записями обучения. [Графики](../evaluation/final_figures.py) строятся из CSV.

Сырые данные попадут в `runs/final-evaluation-20261213-v1/`. После прерывания повторите соответствующую команду без изменения окружения, кода или размеров пакетов. Программа проверит готовые файлы и пропустит их. Если контрольная сумма не совпала, проверьте версию протокола и исходный файл. Результаты BF16 на другой видеокарте могут отличаться.

Для короткой проверки после регистрации добавьте `--smoke` к командам `final_evaluate`, `final_forecast`, `final_verify`, `final_statistics` и `final_videos`. Они используют миры с 958000 по 958039 и первые десять из них для прогнозов. После этого запустите `python -m tests.test_final`. Данные сохраняются в `runs/part4-smoke/`.

## Обучение с нуля

Начните в новой копии проекта без восстановленных весов в `runs/`. Код использует вычислительные ядра Pallas. Загрузка кадров требует около 6 ГБ оперативной памяти. Для исходного кэша требуется около 1 ГБ дискового пространства. Понадобится дополнительное место для его частей, промежуточных весов, состояний оптимизаторов и траекторий.

```bash
uv sync --python 3.12 --extra cuda --extra dataset --extra diagnostics
source .venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export MPLBACKEND=Agg
```

### Подготовка данных

```bash
python -m dreamerv4.data.prepare_data --download --monitors
```

Если файлы уже лежат в `data/`, уберите `--download`. Скрипт проверит [контрольные суммы](../configs/dataset.json). Флаг `--monitors` извлекает [фиксированные кадры](../configs/tokenizer/monitor.json) и проверяет их RGB.

- `data/train.npz` содержит кадры uint8 размером [2001, 250, 63, 63, 3]. Массивы действий, наград, завершений, усечений и начал эпизодов имеют размер [2000, 250]. В одном потоке хранятся разные эпизоды.
- `data/eval.npz` содержит 2 048 игровых фрагментов, 1 752 проверки логики, 512 проверок памяти и 256 длинных фрагментов. Данные использовались для диагностики, но не входили в функцию потерь.
- [Разбиение на 225 и 25 потоков](../splits/data-split-v1.json) используется для подготовки двух частей кэша. В выбранной конфигурации токенизатор, динамика и BC обучались на всех 250 потоках. Отдельной валидационной части среди этих потоков нет.

### Модель мира и политика

```bash
python -m dreamerv4.world_model.train_tokenizer_hud --steps 9000 --batch 256 --weight 0.001
python -m dreamerv4.world_model.decoder_probe --steps 9000 --batch 256 --seed 19 --lr 0.0003
python -m dreamerv4.world_model.prepare_original_ft --batch 256
python -m dreamerv4.world_model.train_original_ft_full
```

Токенизатор обучается с нуля. Декодер интерфейса дообучается отдельно. При сборке используются [настройки токенизатора](../configs/tokenizer/hud.json), [декодера](../configs/tokenizer/decoder.json) и [кэша](../configs/tokenizer/cache.json). Модель динамики получает потоки в исходном порядке и [общую нормализацию](../configs/world_model/cache.json). За 19 000 обновлений с размером пакета 64 создаётся `runs/original-ft-full-seed0/model.npz`. Кэш находится рядом в `latent-cache/`.

```bash
python -m dreamerv4.policy.train_bc_frozen --steps 10000 --batch 64 --seed 0 --lr 0.0003 --out runs/bc-frozen-original-ft-full-seed0-10000
python -m dreamerv4.policy.train_imagination --stage pilot --steps 1000 --horizon 16 --batch 16 --actor-lr 3e-5 --value-lr 3e-4 --gamma 0.997 --lam 0.95 --seed 20261208 --out runs/imagination-h16-1000-seed20261208
```

`--stage pilot` обязателен для парной оценки пилотного запуска. Коэффициенты PMPO и KL заданы в `actor_loss`. На 500 000 обучающих примерах BC достигла точности 43,19% при NLL 1,7284. [Метрики BC](../results/behavior_cloning/bc10000/full-train-metrics.json).

Для обучения от готовой модели восстановите группу `world` или `bc`, подготовьте данные и запустите `python -m dreamerv4.data.rebuild_cache`. Для группы `bc` пропустите повторное обучение BC.

### Проверка модели и пилота

```bash
python -m evaluation.eval --model runs/original-ft-full-seed0/model.npz --every 1 --out runs/wm-evaluation/ledger.jsonl --gif
python -m dreamerv4.policy.evaluate_imagination --rl runs/imagination-h16-1000-seed20261208/policy.npz --name H16-1000 --worlds 20 --repeats 3 --seed-start 920000 --out runs/imagination-h16-1000-real-seed920000
```

[Скрипт оценки](../evaluation/eval.py) проверяет модель на 4 568 фрагментах. В [исходной записи](../results/world_model/ledger.jsonl) отмечено `eligible=false`. Время этапа в метаданных составило 720,8 с без предварительного обучения токенизатора и декодера. Оно превышает лимит исходного соревнования в 600 с.

### Оценка после переобучения

Пилот H16 создаёт план и индекс контекстов. Затем обучите первую серию. Скрипт запускает также диагностические варианты. Итоговые пять политик берутся из варианта A после 1 000 обновлений.

```bash
unset IMPROVEMENTS_DIR
python -m dreamerv4.data.prepare_data --inventory
python -m experiments.sampling.improvements_audit
python -m experiments.sampling.improvements_train
```

```bash
python -m tools.stage_retrained
cd runs/retrained-evaluation
python -m evaluation.final_protocol
python -m evaluation.final_evaluate
python -m evaluation.final_forecast
python -m evaluation.final_verify
python -m evaluation.final_statistics
python -m tools.check_forecasts
python -m evaluation.final_videos
```

[Подготовка оценки](../tools/stage_retrained.py) создаёт отдельный каталог с новым протоколом первой серии и 12 файлами весов. Существующий каталог не перезаписывается. Если он уже подготовлен, начните с `cd`. Результаты появятся внутри него в `results/final/`. При повторении используются те же 1 000 миров. Исходные кривые обучения и замеры времени относятся к архивным весам.

## Как читать результаты

Реальная политика получает до 32 кадров с действиями, которые к ним привели. В начале эпизода подставляется NOOP. Мир задаётся через `PRNGKey(world)`. Случайные числа для среды и политики разделены. Базовая случайная политика выбирает каждое из 17 действий с вероятностью 1/17.

Маска `active` включает последний переход. За ним награды равны нулю. Поле `packed` хранит 22 флага достижений, а `first` содержит номер первого шага с единицы или −1 при отсутствии события. Награда равна числу новых достижений плюс 0,1 изменения здоровья. В [распределениях](../results/final/distribution.csv) время до изготовления кирки рассчитано только по успешным эпизодам.

Прогнозы хранятся массивами [128, 10, 4]. В режиме `closed` после первого кадра политика получает только сгенерированные состояния. В режиме `open` модель повторяет реальные действия, после завершения подставляется NOOP. Начисление награды прекращается при первом завершении в модели, а в режиме `open` ещё и при реальном конце. Для оценки риска модель продолжает траекторию до горизонта, включая хвост NOOP. [Прогнозы](../results/final/forecast.csv) и [ошибки разности](../results/final/gaps.csv) сравнивают одинаковое число шагов.

Для основной оценки независимо перевыбирались пять запусков и 1 000 миров. Во всех группах применялась одна выборка миров. Для каждого запуска балл достижений считался как `exp(mean(log(1 + 100p))) − 1` по 22 долям успеха. Для интервалов использованы процентили 2,5 и 97,5 по 50 000 повторам. Если на всех картах событие не встретилось, нулевой бутстрэп-интервал не доказывает невозможность события. Для фиксированного набора политик верхняя односторонняя граница 95% по 1 000 независимым мирам равна 0,299%.

## Вычислительные ресурсы

[Таблица времени](../results/compute_summary.csv) и [источники замеров](../results/compute_sources.json) охватывают выбранные этапы. Базовый путь с пятью запусками PMPO занял 2 519 с, прочие учтённые эксперименты 22 214 с. Реальная игра заняла 871 с, прогнозы 684 с с учётом загрузки и JIT. Проверка записей, анализ и видео в эти два замера не входят.

| Этап | Время | Границы замера |
|---|---:|---|
| Динамика на 250 потоках | 683,4 с | Только обучение, 721,5 с с подготовкой |
| Проверка модели мира | 101,7 с | Один проход |
| BC10000 | 255,5 с | Только обучение |
| H16-1000 | 191,9 с | Только пилот |
| Серия 1 | около 111,5 мин | Включает обучение, проверку записей и диагностику |
| Серия 2 | около 118 мин | Включает повторы и проверки до формирования таблиц |

Границы замеров пересекаются. Складывать строки с итогами выше нельзя. [Память JAX](../results/world_model/memory-report.json), [журнал обучения](../results/world_model/world_model.csv) и [график потерь](../figures/world_model.png) относятся к модели мира. Общая загрузка GPU за всё время работы не измерялась.
