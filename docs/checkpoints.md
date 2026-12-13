# Веса моделей

Для повторения финальной оценки достаточно скачать **[weights-final.zip](https://github.com/FedorVisa/dreamerv4_tinywmcraft/releases/download/v1.0.0/weights-final.zip)**. Если нужны и ранние эксперименты, выберите полный архив. В нём уже есть все финальные веса.

| Архив из [релиза v1.0.0](https://github.com/FedorVisa/dreamerv4_tinywmcraft/releases/tag/v1.0.0) | Размер | Содержимое |
|---|---:|---|
| [weights-final.zip](https://github.com/FedorVisa/dreamerv4_tinywmcraft/releases/download/v1.0.0/weights-final.zip) | 69,7 МБ | 12 файлов. Модель мира, BC10000 и пять пар «политика и критик» |
| [weights-all.zip](https://github.com/FedorVisa/dreamerv4_tinywmcraft/releases/download/v1.0.0/weights-all.zip) | 123,7 МБ | 80 файлов. Финальные веса, BC3000, пилотные модели и первая серия |

## Установка

После клонирования репозитория откройте его корень в Linux или WSL. Следующие команды скачивают один архив и [файл контрольных сумм](https://github.com/FedorVisa/dreamerv4_tinywmcraft/releases/download/v1.0.0/SHA256SUMS.txt). Для полного набора в первой строке замените `final` на `all`.

```bash
group=final
url=https://github.com/FedorVisa/dreamerv4_tinywmcraft/releases/download/v1.0.0
archive="weights-$group.zip"
curl -fL "$url/$archive" -o "$archive" &&
curl -fL "$url/SHA256SUMS.txt" -o weights.sha256 &&
grep -F "  $archive" weights.sha256 | sha256sum -c - &&
unzip -n "$archive"
```

Если архив уже скачан через браузер, распакуйте его рядом с `README.md`. Не добавляйте внешнюю папку с названием архива. Проверьте путь к модели мира.

```text
checkpoints/local/runs/original-ft-full-seed0/model.npz
```

В полном комплекте для локальной сдачи файлы уже распакованы. В клоне Git и в архиве исходников GitHub весов нет.

**Для финальной оценки** выполните команду из корня проекта.

```bash
python -m tools.checkpoints --group final --restore
```

**Для всех доступных экспериментов** после распаковки полного архива выполните другую команду.

```bash
python -m tools.checkpoints --group all --restore
```

Скрипт на Python 3.12 сверяет размеры и SHA-256, копирует файлы из `checkpoints/local/runs/` в `runs/` и повторно проверяет копии. Метаданные он берёт из репозитория. При совпадении имён и разных контрольных суммах скрипт останавливается без перезаписи. Для проверки без копирования уберите `--restore`. Интернет, JAX и GPU для этой команды не требуются.

Дальше можно [запустить оценку](reproduction.md#финальная-оценка). Для нового обучения используйте отдельную чистую копию проекта.

## Как выбрать подмножество

Флаг `--group` задаёт набор. Группа `final` использует [отдельный список](../checkpoints/final.json). Остальные группы в таблице включают все предыдущие строки.

| Группа | Какие веса добавляет |
|---|---|
| `world` | OriginalFT на 250 потоках с токенизатором, нормализацией, динамикой, предсказанием награды и конца эпизода |
| `bc` | Политику BC10000 |
| `pilots` | Пары политики и критика H16-500, H8-1000, H16-1000 и отдельную политику повторного запуска H16 на шаге 500 |
| `series` | 35 пар первой серии для [второй серии](../configs/signal/protocol.json), по пять запусков A500, A, B, C, D, A1500 и B1500 |
| `all` | BC3000 для раннего сравнения. Эта группа выбрана по умолчанию |

В [общем манифесте](../checkpoints/manifest.json) 85 записей о весах. Для каждой указаны этап, инициализация, архитектура, конфигурация, число обновлений, размер, путь и SHA-256. У пяти промежуточных моделей группа равна `null`. Их можно получить при повторном обучении. Полный набор включает 80 NPZ общим объёмом 161 604 074 байта и использует 44 файла метаданных из репозитория.

[Модели третьей серии](../configs/series3/checkpoints.json) описаны отдельно. Эти 35 дополнительных пар в релиз не входят. Для финальной игры они не нужны. Архивы предназначены для оценки. Для продолжения прерванного обучения нужны промежуточные состояния оптимизатора из каталога самого запуска.

## Загрузка в Python

После восстановления `pilots` или `all` можно загрузить модель, BC и пилотный H16. В NPZ параметры записаны как `arr_N`, метаданные хранятся в поле `meta`. Проверка хеша защищает от смешивания весов разных моделей мира.

```python
from pathlib import Path
from dreamerv4.world_model import train
from dreamerv4.policy import train_bc_frozen as bc
from dreamerv4.policy.train_imagination import load_value

path = Path("runs/original-ft-full-seed0/model.npz")
model = train.load_model(path)
backbone = bc.file_hash(path)
prior, _ = bc.load_policy(Path("runs/bc-frozen-original-ft-full-seed0-10000/policy.npz"), backbone)
run = Path("runs/imagination-h16-1000-seed20261208")
actor, _ = bc.load_policy(run / "policy.npz", backbone)
critic, metadata = load_value(run / "value.npz")
assert metadata["backbone_sha256"] == backbone
```

## Что используется в финальном сравнении

- `runs/original-ft-full-seed0/model.npz` содержит общую модель мира.
- `runs/bc-frozen-original-ft-full-seed0-10000/policy.npz` содержит базовую политику.
- `runs/imagination-improvements-20261212-v1/train/<seed>/A/1000/` содержит `policy.npz` и `value.npz` для каждого из пяти запусков с 6121201 по 6121205. При игре выбор действий зависит от политики. Критик загружается для проверки целостности.

Метаданные связывают эти файлы с [планом обучения](../configs/sampling/protocol.json). В названиях каталогов указано число обновлений политики. В вариантах C и D на 1 000 обновлений политики приходится 1 500 обновлений критика.
