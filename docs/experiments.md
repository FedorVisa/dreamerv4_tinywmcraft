# Дополнительные эксперименты

В трёх сериях использовались общая модель мира и одна исходная политика BC. В пяти запусках менялось начальное значение генератора для этапа обучения внутри модели. Эти миры использовались для разработки и не входят в [финальную оценку](../results/final/main.csv). Планы в JSON описывают исходные запуски. Новые результаты сохраняются в `runs/`.

## Проверка готовых результатов

```bash
python -m tools.check_results
python -m tools.check_results --bootstrap
```

Первая команда пересчитывает интервалы пилота, результаты первой серии, ранжирование действий и показатели сна. Вторая дополнительно повторяет бутстрэп с 50 000 перевыборок. Для проверки нужны только сохранённые данные и NumPy. Чтобы проверить каждый переход, потребуется заново получить траектории.

## Проверки BC и награды

После [обучения BC10000](reproduction.md#обучение-с-нуля) обучите отдельную политику с 3 000 обновлений. Если восстановили `all` из [полного архива](checkpoints.md), пропустите первую команду. Для старого скрипта записи видео нужны FFmpeg с libx264 и шрифт DejaVu Sans Mono из пакета `fonts-dejavu-core` в Ubuntu.

```bash
python -m dreamerv4.policy.train_bc_frozen --steps 3000
python -m dreamerv4.policy.evaluate_bc_real --ffmpeg ffmpeg
```

[Сравнение в среде](../results/behavior_cloning/native.json) охватывает случайную политику, BC3000 и BC10000 на десяти мирах с 910000 по 910009. [Кривые обучения](../figures/bc.png) и [метрики BC](../results/behavior_cloning/bc10000/full-train-metrics.json) отражают предсказание действий по записям.

Для проверки награды нужны полные обучающие данные, кэш латентов и записи предыдущего запуска. Сравниваются исходный модуль модели мира, отдельный прогноз по текущему состоянию и действию и дообученная копия модуля для следующего состояния. В финальном обучении агента используется исходный модуль.

```bash
python -m dreamerv4.policy.replay_bc_observations
python -m dreamerv4.reward.train_reward_twohot
python -m dreamerv4.reward.evaluate_reward_long
python -m dreamerv4.reward.finetune_reward_post
python -m dreamerv4.reward.evaluate_reward_post
python -m dreamerv4.reward.prepare_reward_control_probes
python -m dreamerv4.reward.evaluate_reward_control_probes
python -m dreamerv4.reward.summarize_reward_control_probes
python -m dreamerv4.reward.reward_choice_value
```

[Длинные траектории](../results/reward/twohot/summary.json) · [Прогноз по следующему состоянию](../results/reward/post/summary.json) · [Ранжирование и смерть агента](../results/reward/control/summary.json) · [Ценность выбора](../results/reward/control/choice-value.json) · [График](../figures/reward-control.png)

Для сравнения BC со случайной политикой выбраны четыре состояния в каждом из десяти миров. Для всех 40 пар оценены горизонты 8, 16 и 32. При перевыборке состояния из одного мира остаются вместе.

## Горизонт и число обновлений

Сначала выполните [пилот H16-1000 и его оценку](reproduction.md#проверка-модели-и-пилота). Два дополнительных обучения начинаются с BC10000 при seed 20261208. После восстановления `pilots` пропустите первые две команды. Для последней проверки нужны индексы контекстов и кэш от собственного обучения пилота.

```bash
python -m dreamerv4.policy.train_imagination --stage pilot --steps 500 --horizon 16 --out runs/imagination-h16-pilot-seed20261208
python -m dreamerv4.policy.train_imagination --stage pilot --steps 1000 --horizon 8 --out runs/imagination-h8-1000-seed20261208
python -m dreamerv4.policy.evaluate_imagination
python -m dreamerv4.policy.evaluate_imagination --rl runs/imagination-h8-1000-seed20261208/policy.npz --name H8-1000 --out runs/imagination-h8-1000-real-seed920000
python -m dreamerv4.policy.evaluate_imagination --rl runs/imagination-h16-1000-seed20261208/checkpoints/policy-step00500.npz --checkpoint-step 500 --name H16-rerun500 --out runs/imagination-h16-rerun500-real-seed920000
python -m dreamerv4.policy.probe_imagination --batches 4 --horizon 16 --policies configs/evaluation/probe-policies.json --out runs/horizon-probe
```

H8-1000 и H16-500 предусматривают по 128 000 переходов, H16-1000 предусматривает 256 000. [Повторный запуск на шаге 500](../results/ablations/horizon/checkpoint500-comparison.json) отличается от исходного пилота. В [первом сравнении](../results/ablations/horizon/result.json) BC получила 3,9033 балла, а в [парном запуске H16-1000](../results/imagination/h16-1000/native.json) 3,9450. В каждой из 10 000 перевыборок 20 миров с 920000 по 920019 три повтора одного мира остаются вместе. Интервалы приведены без поправки на число сравнений.

[Обучение пилота](../figures/h16-500.png) · [Сравнение горизонтов](../figures/horizon.png) · [Короткие продолжения в модели](../results/ablations/horizon/fixed-model-probe.json)

## Серия 1. Выбор контекстов и предварительное обучение критика

[План обучения](../configs/sampling/protocol.json) · [Оценка в среде](../configs/sampling/native-plan-v2.json) · [Все сравнения](../results/sampling/results.json) · [Эпизоды](../results/sampling/episodes.csv)

| Вариант | Выбор контекстов | Предварительных шагов критика | Обновлений политики |
|---|---|---:|---:|
| A | Равномерный | 0 | 1 000 |
| B | Смешанный | 0 | 1 000 |
| C | Равномерный | 500 | 1 000 |
| D | Смешанный | 500 | 1 000 |
| A1500 и B1500 | Продолжение A и B | 0 | 1 500 |

При смешанном выборе каждый пакет с равной вероятностью берётся из всех контекстов или только из контекстов без кирки. [Извлечение инвентаря](../dreamerv4/data/prepare_data.py) использует восемь участков изображения и шаблоны проверяющей программы. Все метки получены из обучающих записей.

Для полного запуска нужны H16-1000, его кэш и датасет. Предварительная проверка сверяет хеши, границы контекстов и пиксели. В [архивном аудите](../configs/sampling/audit.json) упомянуты отдельные эксперименты с составной политикой. Она не участвует в этой серии.

```bash
unset IMPROVEMENTS_DIR
python -m dreamerv4.data.prepare_data --inventory
python -m experiments.sampling.improvements_audit
python -m experiments.sampling.improvements_train
python -m experiments.sampling.improvements_real
python -m experiments.sampling.improvements_probe
python -m experiments.sampling.improvements_stats
python -m experiments.sampling.improvements_behavior
python -m experiments.sampling.improvements_verify
python -m experiments.sampling.improvements_figures
```

Использованы пять значений seed с 6121201 по 6121205 и 300 миров с 958000 по 958299. Размер пакета равен 30, ключ политики 470512. На BC приходится 300 эпизодов, на шесть вариантов RL суммарно 9 000. При расчёте интервалов миры и запуски перевыбираются независимо, а индексы миров одинаковы для всех политик. Для семи основных сравнений применена поправка Бонферрони.

При одинаковом числе обновлений политики C опередил A на 0,041 [−0,153, +0,235]. При одинаковом числе запланированных переходов разница C и A1500 составила −0,061 [−0,234, +0,111]. Оба интервала включают ноль.

[Награды](../figures/sampling/returns.png) · [Обучение](../figures/sampling/training.png) · [Контексты](../figures/sampling/contexts-advantages.png) · [Критик](../figures/sampling/critic-mc.png) · [Достижения](../figures/sampling/achievements.png)

## Серия 2. Проверка сигнала награды

После первой серии переходите сразу к блоку с `set -e`. Если начинаете с [архивных весов](checkpoints.md), в чистой копии сначала восстановите первую серию и заново получите результаты игры.

```bash
unset IMPROVEMENTS_DIR
python -m tools.checkpoints --group series --restore
python -m experiments.sampling.improvements_real
python -m experiments.sampling.improvements_stats
```

Для проверки архивного варианта используются [предсказания критика и награды BC](../results/sampling/probe-inputs.npz) при совпадении хеша исходного протокола. При новом обучении нужны собственные прогнозы. Начните с пустого каталога второй серии. Каждый этап ведёт отдельный журнал. Протокол создаётся один раз.

```bash
set -e
python -m experiments.signal.signal_diagnostics_run common
python -m experiments.signal.signal_diagnostics_run roll
python -m experiments.signal.signal_diagnostics_run sleep smoke
python -m experiments.signal.signal_diagnostics_run protocol
python -m experiments.signal.signal_diagnostics_run contexts
python -m experiments.signal.signal_diagnostics_run experiment actions
python -m experiments.signal.signal_diagnostics_run sleep
python -m experiments.signal.signal_diagnostics_run experiment policies
python -m experiments.signal.signal_diagnostics_run experiment terminal
python -m experiments.signal.signal_diagnostics_run extra
python -m experiments.signal.signal_diagnostics_run stats
python -m experiments.signal.signal_diagnostics_run explore
python -m experiments.signal.signal_diagnostics_run verify
python -m experiments.signal.signal_diagnostics_run figures
python -m experiments.signal.signal_diagnostics_run tables
```

[План](../configs/signal/protocol.json) использует те же 300 миров и пять запусков. Веса фиксированы. Для парных интервалов выполнено 5 000 перевыборок с сохранением групп действий и повторов. Пустая ячейка CSV означает, что показатель недоступен. [Проверка](../results/signal/verification.json) фиксирует исходники после исправления масок и обработки конца эпизода.

| Проверка | Результат и данные |
|---|---|
| Ранжирование действий | [256 начальных состояний](../configs/signal/contexts.json), по четыре действия и восемь продолжений. На H16 совпадение порядка пар для BC составило 56,45%. Ничья даёт 0,5 балла. [Таблица](../results/signal/ranking.csv) · [График](../figures/signal/01-ranking.png) |
| Знак преимущества PMPO | Вариант C, seed 6121201, H16. Совпадение знака с оценкой действий в среде составило 51,56% [48,93%, 54,30%]. [Варианты центрирования](../results/signal/signal.csv) · [График](../figures/signal/02-sign.png) |
| Сон | В 6 000 парных эпизодах менялись только шансы действия SLEEP между B и C. [Эпизоды](../results/signal/sleep-episodes.csv) · [Оценки](../results/signal/sleep.csv) · [График](../figures/signal/06-sleep.png) |
| Калибровка критика | 192 контекста, четыре продолжения и горизонты до 128. [Подвыборка завершений](../results/signal/terminal.csv) включает 16 контекстов и один запуск. [График](../figures/signal/08-calibration.png) |
| Точность прогноза | На H64 разность дисконтированной награды A1500 и BC составила +0,524 в модели и +0,199 в игре. Этого недостаточно для вывода об эксплуатации ошибок модели. [Таблица](../results/signal/policies.csv) · [График](../figures/signal/11-gap.png) |

[Принудительный сон](../results/signal/forced.csv) и [разложение ошибки](../results/signal/partition.csv) изучались после основных проверок. В анализе до конца эпизода повторная компиляция изменила часть действий. При воспроизведении размер подгрупп может меняться. [Сверка действий](../results/signal/prefix.csv).

## Серия 3. Дисконтирование, группы и завершение эпизода

[Протокол](../configs/series3/protocol.json) · [Изменение группового расчёта](../configs/series3/group-amendment.json) · [Калибровка](../configs/series3/calibrator.json) · [Проверка](../results/series3/verification.json) · [Контрольные суммы](../results/series3/archive.json)

На 300 мирах с 962000 по 962299 BC получила 3,7933 балла, A997 получила 4,2030, A1500 получила 4,2537. Всего 46 политик сыграли 13 800 эпизодов. Из них 138 воспроизведены независимо.

G990 и G970 меняют коэффициент дисконтирования. K4 повторяет каждый из четырёх контекстов четыре раза. LOO меняет оценку преимущества первого действия, CRN задаёт общий шум внутри группы. После поправки Бонферрони все четыре основных интервала включают ноль. Калибровка не прошла критерий NLL на отложенных данных. Полного обучения CAL997 не было.

Для повторения сначала выполните полный путь первых двух серий в чистой копии. Нужны данные, кэш, индексы H16, истории обучения и диагностические массивы. Ниже приведён порядок исходного запуска, в котором калибровка не прошла отбор.

```bash
python -m experiments.series3.series3_run test
python -m experiments.series3.series3_run audit
python -m experiments.series3.series3_run common
python -m experiments.series3.series3_run train discount
python -m experiments.series3.series3_run group smoke
python -m experiments.series3.series3_run group group
python -m experiments.series3.series3_run calibration
python -m experiments.series3.series3_run group crn
python -m experiments.series3.series3_run real
python -m experiments.series3.series3_run probe fixed variance paths
python -m experiments.series3.series3_run diagnostics
python -m experiments.series3.series3_run stats
python -m experiments.series3.series3_run hazard
python -m experiments.series3.series3_run verify
python -m experiments.series3.series3_run paired
python -m experiments.series3.series3_run figures
```

В код включено исправление общей начальной оценки ценности. Незавершённый запуск на 74 шага исключён. В [индексе весов](../configs/series3/checkpoints.json) перечислены 35 новых пар с хешами. В архив входят их метаданные. Контрольные варианты A997 и A1500 взяты из первой серии.

[Сводка](../results/series3/summary.csv) · [Отдельные запуски](../results/series3/by-seed.csv) · [Разности](../results/series3/effects.csv) · [Риск завершения](../results/series3/hazard.csv) · [Графики](../figures/series3/) · [Выбранные абляции](../results/final/ablations.csv)
