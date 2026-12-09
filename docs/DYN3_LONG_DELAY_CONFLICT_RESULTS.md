# DYN-3 — conflicting update при длинной внутренней задержке

**Дата:** 9 декабря 2026  
**Статус:** exploratory CPU experiment completed; общий DYN-3 gate остаётся открытым.  
**Цель:** проверить, сохраняется ли корректный retrieval после противоречивого update при восьми последовательных внутренних переходах без новых внешних observations.

## Краткий результат

На той же синтетической задаче с двумя исходными key/value associations, изменением одной связи и внутренним goal signal результат воспроизвёлся на трёх seed (17, 29, 43).

При evaluation delay 8 средние показатели internal mode:
- точность по изменённому ключу — **98.46%**;
- точность по неизменённому ключу — **92.47%**;
- возврат старого значения изменённого ключа — **1.47%**.

При этом controls заметно слабее. Это подтверждает узкий proof-of-mechanism на восьми внутренних переходах, но не снимает distractor failure и не доказывает общую когнитивную устойчивость.

## Протокол

Runner и задача не менялись относительно базового [conflicting-update experiment](DYN3_CONFLICTING_UPDATE_RESULTS.md).

- 2 исходные ассоциации, 4 symbols;
- одно последующее противоречивое событие, меняющее значение одного ключа;
- goal задаётся harness и передаётся только через internal transitions;
- 900 training steps на seed;
- batch size 64;
- during training delay случайно выбирается от 1 до 8 последовательных внутренних шагов;
- evaluation delays: 1 и 8;
- 16 batches × 64 episodes = 1,024 evaluation episodes на seed и delay;
- seeds: 17, 29, 43;
- устройство: CPU.

Каждый внутренний переход выполнялся с delta_t=1.0; delay 8 означает восемь последовательных вызовов internal transition, а не один переход с delta_t=8. Архитектура, размер задачи, optimizer, learning rate, memory slots и evaluation procedure не менялись.

### Средние метрики по трём seed

Проценты — простое среднее по seed. Old-value rate рассчитан только среди эпизодов, где goal указывает на изменённый ключ.

| Delay | Mode | Updated-key accuracy | Old-value rate | Unchanged-key accuracy |
|---:|---|---:|---:|---:|
| 1 | internal | **95.84%** | **1.92%** | **87.61%** |
| 1 | frozen | 59.60% | 10.69% | 28.22% |
| 1 | no_drive | 43.76% | 10.30% | 44.69% |
| 1 | shuffled_goal | 44.86% | 8.49% | 45.93% |
| 1 | reset | 23.85% | 24.38% | 24.03% |
| 1 | stale_old_value | 0.00% | 100.00% | 100.00% |
| 8 | internal | **98.46%** | **1.47%** | **92.47%** |
| 8 | frozen | 58.09% | 10.89% | 30.51% |
| 8 | no_drive | 32.87% | 13.05% | 50.69% |
| 8 | shuffled_goal | 37.90% | 13.14% | 49.46% |
| 8 | reset | 25.99% | 23.88% | 23.22% |
| 8 | stale_old_value | 0.00% | 100.00% | 100.00% |

### Internal mode — разброс между seed

| Seed | Delay | Updated-key accuracy | Old-value rate | Unchanged-key accuracy |
|---:|---:|---:|---:|---:|
| 17 | 1 | 100.00% | 0.00% | 99.61% |
| 17 | 8 | 100.00% | 0.00% | 100.00% |
| 29 | 1 | 87.52% | 5.76% | 63.42% |
| 29 | 8 | 95.76% | 4.05% | 77.62% |
| 43 | 1 | 100.00% | 0.00% | 99.80% |
| 43 | 8 | 99.62% | 0.38% | 99.80% |

Seed sensitivity остаётся заметной, особенно по неизменённой связи. Однако по изменённому ключу каждый из трёх seed при delay 8 превысил 95%.

Нельзя интерпретировать среднюю точность delay 8 как доказательство, что длинная задержка «лучше» короткой. В этом запуске модель обучалась на случайных задержках 1–8, а evaluation delay 1 и 8 сравнивались внутри одного обученного профиля.

## Controls

- internal: корректный goal signal передаётся в каждом внутреннем шаге;
- frozen: состояние не обновляется между observation и retrieval;
- no_drive: внутренний transition выполняется с нулевым drive;
- shuffled_goal: drive перемешан между эпизодами;
- reset: состояние сбрасывается до retrieval;
- stale_old_value: намеренно возвращает старое значение изменённого ключа.

Stale baseline подтверждает ожидаемую семантику: 0% по обновлённому ключу, 100% возврата старого значения, 100% по неизменённому ключу.

## Воспроизводимость и среда

Источник: Experiment main. Локальные Git blob SHA совпали с актуальными SHA GitHub:

- worker/train_temporal_memory_conflicts.py — b4e1c316360b4ba18fca8f5432bd622570021044;
- tests/test_temporal_memory_conflicts.py — b08f7902fd74e8bb5b883476fcaf74a090cf35f7;
- worker/temporal_memory_core.py — 8b0019a897dcb096b780f7f227b11c127876085e.

Environment:
- Python 3.13.5;
- PyTorch 2.10.0+cpu;
- pytest 9.0.2;
- CPU only, one PyTorch thread;
- pytest -q tests/test_temporal_memory_conflicts.py: **3 passed**.

Обучение выполнялось тремя последовательными порциями по 300 шагов с сохранением того же объекта Core, optimizer и RNG между порциями; суммарно каждый seed получил ровно 900 шагов. Время в этой среде: seed 17 — 86.61 s; seed 29 — 76.89 s; seed 43 — 84.24 s. Эти значения не являются оценкой времени на ПК пользователя.

Как и в предыдущем запуске, полный git checkout в computational environment не выполнялся. Тестировались побайтно совпадающие копии указанных source files. Full checkout replay остаётся отдельной задачей.

## Интерпретация и ограничения

1. Результат подтверждает корректный retrieval в узкой задаче после восьми последовательных внутренних переходов.
2. Goal signal по-прежнему предоставляется synthetic harness; система не формирует цель самостоятельно.
3. Проверяется правильность retrieval, не физическое стирание старого представления из STM/LTM.
4. Пространство задачи мало: два ключа, четыре символа, без distractor associations. Известный провал на distractors остаётся нерешённым.
5. Training и evaluation принадлежат одному семейству синтетической задачи; это не независимый доменный benchmark и не языковой тест.
6. Три seed показывают seed sensitivity; особенно различается точность по неизменённой ассоциации.
7. Не проверены Prediction Error, multi-timescale LTM write policy, самостоятельное формирование целей, двусторонняя LLM-интеграция, production-ресурсная пригодность или субъективный опыт.

## Решение и следующий шаг

**Long-delay check до 8 внутренних шагов: exploratory gate пройден для этой узкой задачи. Общий DYN-3 gate остаётся открытым.**

Следующий шаг:
1. Не менять текущий конфликтный harness одновременно с задачей и механизмом.
2. Выполнить отдельные ablations STM, LTM, shared updater и temporal transition/internal drive.
3. Затем выполнить full checkout replay и проверить managed Python 3.11 / PyTorch 2.11.0.
4. После этого отдельно решить, какой адресный эксперимент нужен для distractor robustness.

Multi-timescale write cadence и Prediction Error не добавлять в эти ablations; это отдельные гипотезы следующего исследовательского цикла.


## Compatibility caveat — 9 December 2026

The repository declares Python support as **>=3.11,<3.13** in pyproject.toml. The isolated managed ML environment pins **torch==2.11.0** in requirements-engine.txt. The exploratory runs documented here used **Python 3.13.5 + PyTorch 2.10.0+cpu**, which is outside the declared Python range and does not match the managed engine's PyTorch pin.

These results demonstrate behavior in the available CPU research environment only. They do **not** certify compatibility with the supported Workbench configuration. The current compute container has no Python 3.11 interpreter installed, so a supported-environment replay remains pending.
