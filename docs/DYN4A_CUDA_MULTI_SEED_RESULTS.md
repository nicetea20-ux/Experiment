# DYN-4A — target CUDA multi-seed causal validation

**Дата:** 9 декабря 2026  
**Статус:** узкий DYN-4A gate пройден для synthetic conflicting-update retrieval task; общий DYN-3 gate остаётся открытым.  
**Run ID:** `20261209T182933660102Z`  
**Источник:** пользовательский архив Experiment Workbench `2.zip`.

## 1. Протокол и среда

На целевом ПК выполнен фиксированный протокол без изменения параметров между seed:

- Windows 10 IoT Enterprise LTSC;
- Python **3.11.18**;
- PyTorch **2.11.0+cu128**;
- CUDA **12.8**;
- NVIDIA GeForce RTX 4060, **8187 MiB VRAM**;
- seed: **17, 29, 43**;
- 900 optimizer steps на каждый seed;
- batch size 64;
- 4 symbols, 2 key/value pairs;
- contradictory update меняет одну из двух связей;
- training delay выбирается от 1 до 4 internal transitions;
- evaluation delay: 1 и 4;
- 16 evaluation batches × 64 episodes = **1,024 held-out episodes на seed и delay**;
- device: CUDA;
- Qwen и другие языковые модели не загружались.

Среднее wall time обучения: seed 17 — 25.267 s; seed 29 — 25.189 s; seed 43 — 25.570 s. Это время данного запуска, а не универсальная оценка производительности.

Evaluation использует отдельный RNG stream от training. Внутри каждого evaluation batch все режимы получают один и тот же batch эпизодов, поэтому comparisons paired на уровне эпизодов.

## 2. Основной результат: правильный внутренний сигнал

Проценты ниже — среднее по трём seed. Для каждого seed и delay было 1,024 held-out episodes; updated и unchanged subsets имеют одинаковый размер.

| Delay | Overall | Updated-key accuracy | Unchanged-key accuracy | Old-value rate |
|---:|---:|---:|---:|---:|
| 1 | **99.67%** | **99.67%** | **99.68%** | **0.13%** |
| 4 | **99.51%** | **99.23%** | **99.80%** | **0.57%** |

### Разброс по seed

| Seed | Delay | Overall | Updated key | Unchanged key | Old-value rate |
|---:|---:|---:|---:|---:|---:|
| 17 | 1 | 100.00% | 100.00% | 100.00% | 0.00% |
| 17 | 4 | 100.00% | 100.00% | 100.00% | 0.00% |
| 29 | 1 | 99.02% | 99.01% | 99.04% | 0.40% |
| 29 | 4 | 98.54% | 97.70% | 99.40% | 1.72% |
| 43 | 1 | 100.00% | 100.00% | 100.00% | 0.00% |
| 43 | 4 | 100.00% | 100.00% | 100.00% | 0.00% |

## 3. Контрольные режимы

Средняя overall accuracy по трём seed:

| Mode | Delay 1 | Delay 4 |
|---|---:|---:|
| internal — correct episode-aligned drive | **99.67%** | **99.51%** |
| frozen — no internal transition | 48.76% | 47.98% |
| no_drive — zero internal drive | 45.64% | 44.86% |
| shuffled_goal — goal drive from another episode | 46.16% | 44.14% |
| reset — recurrent state reset before retrieval | 24.74% | 25.91% |
| shuffled_state — recurrent state from another episode | 25.85% | 24.19% |
| random_state — randomized recurrent tensors | 24.54% | 25.88% |
| stale_old_value — deliberately return the pre-update value | 50.68% | 49.06% |

У `stale_old_value` ожидаемая семантика: 0% по изменённому ключу и 100% по неизменённому; общая точность около 50% получается за счёт правильного ответа только на неизменённом ключе.

### Особенность frozen на seed 43

У seed 43 режим `frozen` имеет выраженную одностороннюю ошибку:

- delay 1: updated-key 93.89%, unchanged-key 6.00%, overall 49.51%;
- delay 4: updated-key 91.81%, unchanged-key 5.01%, overall 49.51%.

Он почти всегда выбирает путь updated-key, но почти всегда ошибается на unchanged-key. Это важная mode-specific аномалия, которую нужно сохранить в диагностике. Она не приближает frozen к internal по общей метрике и не меняет порядок результатов.

## 4. Checkpoint reproducibility

Для всех трёх seed:

- train-time evaluation JSON сохранён;
- checkpoint Core + readout сохранён;
- checkpoint повторно загружен в evaluation-only режиме;
- evaluation-only JSON полностью совпадает с исходной оценкой;
- `checkpoint_round_trip_exact = true`.

Все три seed завершены с exit code 0. Автоматический отчёт намеренно оставил статус `OPEN — human review required`; научный статус устанавливается отдельной проверкой отчёта, а не самим runner.

## 5. Интерпретация

В рамках этой конкретной synthetic task результат показывает, что:

1. корректный internal drive в сочетании с episode-specific recurrent state даёт почти безошибочный retrieval на обеих связях;
2. эффект воспроизводится на трёх seed и обеих задержках;
3. zero-drive и shuffled-goal не воспроизводят результат, то есть одного факта recurrent update недостаточно;
4. сброс, чужое состояние и случайное состояние разрушают retrieval;
5. сохранение/повторная загрузка checkpoint не меняет метрики.

**Решение:** DYN-4A causal gate считается пройденным в заявленном узком scope — воспроизводимый causal effect no-input transitions на held-out conflicting-update task.

Это решение не закрывает общий DYN-3 gate и не означает, что решены все формы памяти или автономной динамики.

## 6. Ограничения, которые остаются открытыми

- Задача мала: 2 associations и 4 symbols.
- Goal drive задаётся synthetic harness; автономное формирование целей не проверялось.
- Измеряется retrieval, а не физическое стирание старого представления из всех ячеек STM/LTM.
- Известный провал на distractor associations остаётся нерешённым: 6+2 distractor task ранее устраняла преимущество internal goal; попытка 6+1 завершилась timeout без метрик.
- Не проверены state geometry/diversity, attractor/collapse risk на длинных траекториях, долговременная стабильность, естественный язык, production resource suitability или субъективный опыт.
- DYN-4B — отдельная следующая проверка; данный результат не является языковой интеграцией.

## 7. Следующий этап

Перейти к DYN-4B: использовать имеющуюся локальную Qwen3-1.7B-Base как замороженный language probe; передавать её скрытые представления в Temporal Memory Core и возвращать состояние Core в языковой путь через обучаемый adapter. Сравнить правильное состояние с no-Core/frozen/reset/shuffled/random controls на русскоязычных held-out задачах. Не выбирать production language model и не скачивать большие checkpoints до прохождения DYN-4B.
