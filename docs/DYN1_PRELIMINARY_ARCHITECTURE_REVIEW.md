# DYN-1 — архитектурный обзор и план проверок

**Первичная дата проверки:** 8 декабря 2026 года  
**Дополнение:** 9 декабря 2026 года проведён отдельный source audit Continuous Memory Machines (CMM).  
**Статус:** исходный DYN-1 обзор закрыт; выводы о том, что архитектура не выбрана, относятся к состоянию на 8 декабря. С 9 декабря рабочей архитектурной гипотезой является вариант B — центральная языковая модель + интегрированный temporal-memory circuit на принципах CMM с механизмом непрерывного времени CfC/LTC. Решение и единая последовательность работ закреплены в [TRAJECTORY_NEURAL_CORE.md](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/TRAJECTORY_NEURAL_CORE.md). Это выбранный исследовательский маршрут, а не доказанная/production-готовая архитектура. NC1 model selection отложен до подтверждения динамики и языковой интеграции.
**Область:** AI Girlfriend Next / Experiment Workbench  
**Целевое оборудование:** Windows 10, RTX 4060 8 GB VRAM, RAM 16 GB, Intel Core i5.

## 0. Краткий вывод

В проверенных открытых решениях пока не найден готовый продукт, который одновременно:
1. обладает достаточной языковой компетентностью;
2. поддерживает сохраняемое внутреннее рекуррентное/латентное состояние;
3. самостоятельно обновляет его без нового внешнего токена;
4. связывает это обновление с дальнейшей глубокой когнитивной обработкой;
5. устойчиво и экономично работает на Windows 10 / RTX 4060 8 GB / RAM 16 GB.

Это не означает, что такая архитектура невозможна. Это обозначает конкретный пробел между современными recurrent/looped LLM и нашей задачей.

**Главное уточнение:** «рекуррентная модель» не означает «модель думает сама, когда нет входных данных». RWKV обновляет recurrent state при обработке токенов. Ouro делает несколько внутренних проходов на токен. CTM имеет внутреннее временное измерение и внутренние шаги, но стандартный публичный `forward` всё ещё вызывается с внешним входом и сбрасывает внутреннее состояние в обученные начальные значения. Нужен отдельный проверяемый механизм автономного state transition.

**Состояние на 8 декабря:** три архитектурных семейства были оставлены открытыми после первого обзора. **Обновление на 9 декабря:** после отдельного поиска CMM и проверки исходников выбран один рабочий маршрут — вариант B (центральная языковая модель + интегрированный temporal-memory circuit). Варианты A и C сохраняются как контроль/отложенная альтернатива, а не параллельные направления. Следующий этап — короткий опровергающий prototype, а не новый широкий обзор.

## 1. Критерии оценки

Каждый кандидат оценивается по разным, не взаимозаменяемым свойствам:

- **R — Residency:** веса и рабочий backend могут оставаться загруженными.
- **S — State persistence:** внутреннее состояние можно сохранить и продолжить.
- **U — Autonomous update:** модель выполняет содержательный внутренний шаг без нового внешнего сообщения/токена.
- **I — Integration:** внутреннее состояние влияет на дальнейшую обработку тем же когнитивным процессом.
- **L — Language:** есть полноценный языковой путь и пригодность для русского языка.
- **W — Windows/runtime:** доступен реальный runtime для Windows 10 / RTX 4060.
- **E — Economy:** есть основания рассчитывать на допустимую ресурсную стоимость; окончательно решает только измерение.

Статусы:
- **Подтверждено** — прямо следует из проверенного кода/документации.
- **Частично** — есть механизм, но часть требований отсутствует.
- **Не подтверждено** — нельзя выводить из имеющихся источников.
- **Не подходит сейчас** — конкретная реализация конфликтует с целевой платформой или архитектурным требованием.

## 2. Сравнительная матрица первого прохода

| Кандидат / семейство | Что действительно даёт | U: шаг без внешнего токена | Связь с языковым интеллектом | Практическая оценка |
|---|---|---|---|---|
| RWKV-7 G1l 1.5B | Рекуррентная языковая модель с постоянным размером состояния и продолжением cache между вызовами | Не подтверждено в штатном autoregressive пути; обновление идёт при обработке токенов | Один языковой recurrent model | Лучший первый практический runtime-кандидат |
| Ouro-2.6B-Thinking | Weight-tied / looped LLM, один decoder stack повторяется 4 раза на токен | Нет: loop-проходы относятся к обработке токена | Единая LLM с внутренней глубиной вычисления | Сильный кандидат для latent-depth, но заметный риск runtime и стоимости |
| Continuous Thought Machine (CTM) | Нейронная сеть с внутренними временными тиками, neuron-level temporal processing и synchronization representation | Частично: внутренние тики есть внутри вызова, но stock forward требует внешний input и сбрасывает state на каждом новом вызове | Не LLM; нужен языковой encoder/интеграция | Лучший отдельный прототип динамического контура |
| CfC / LTC / CT-LLM | Небольшие continuous-time/recurrent state transition mechanisms; у CT-LLM есть paper и официальный research-code repo | Динамика задаётся предыдущим латентным состоянием и временем; автономную полезную деятельность нужно проверить отдельно | CfC/LTC не LLM; CT-LLM — research language model implementation | Кандидаты для отдельного интегрированного контура/continuous-time language path, но не production-ready |
| Latent Recurrent Thoughts (LRT) | Малый recurrent latent reasoner передаёт непрерывные представления замороженному LLM-декодеру | Есть recurrent latent steps, но основной LLM может оставаться frozen | Модульная схема | Полезный сравнительный пример, но не принимается as-is: не должен заменять центральную модель вспомогательным модулем |

Матрица отражает не общий рейтинг качества моделей, а пригодность к нашей архитектурной задаче.

## 2.1. Итоговый source audit (8 декабря 2026)

### RWKV-7 G1l

Официальная [RWKV llama.cpp guide](https://wiki.rwkv.com/inference/llamacpp) подтверждает общую поддержку RWKV-6/7 в llama.cpp и перечисляет Windows NVIDIA CUDA packages, включая CUDA 12.4+. Это подтверждает documented Windows runtime route для семейства, но не гарантирует, что конкретный сторонний GGUF G1l будет безошибочно работать в нашей сборке.

В карточке community [G1l GGUF](https://huggingface.co/shoumenchougou/RWKV7-G1l-1.5B-GGUF) указаны Q4_K_M/Q5_K_M/Q6_K/Q8_0/FP16. Автор проверял Q6 через Ollama, а не публиковал полный тест конкретного Q4_K_M файла в нашей llama.cpp b12811. Следовательно, первый runtime smoke-test должен подтвердить именно выбранный файл/adapter/backend.

**Аудиторский вывод:** хороший первый recurrent-LM baseline для state continuation. Автономный латентный шаг без нового токена в штатной реализации не подтверждён.

### CTM

Официальный [репозиторий CTM](https://github.com/SakanaAI/continuous-thought-machines) содержит код и Apache-2.0 license. Инспекция публичного `ContinuousThoughtMachine.forward` показывает, что `activated_state` и `trace` инициализируются заново при каждом вызове; публичный интерфейс принимает внешний вход `x` и не предоставляет полноценный persistent `state_in/state_out` между отдельными forward calls.

**Аудиторский вывод:** CTM — хороший кандидат для исследования интегрированного временного нейронного контура, но не готовая центральная LLM и не готовый persistent runtime. Требуется stateful adapter и связь с латентным представлением языковой модели.

### Ouro-2.6B-Thinking

Официальный проект Ouro описывает четыре повторных прохода shared decoder stack. Это добавляет глубину обработки токена, но не автономную работу между токенами. [llama.cpp PR #29823](https://github.com/ggml-org/llama.cpp/pull/29823) на дату проверки остаётся открытым и не слитым; публикации автора PR не дают полного end-to-end подтверждения точной связки Ouro-2.6B-Thinking Q4 + Windows 10 + RTX 4060. Официальная страница проекта также указывает на изменения в vLLM: v0.26.0 — последняя версия с native support, в v0.27.0 поддержку удалили.

**Аудиторский вывод:** оставить в shortlist как looped LLM; сначала reference test с захватом состояний по проходам и измерением цены 1/2/4 loops. Не считать решение непрерывности.

### CfC/LTC и CT-LLM

[Официальный CfC repository](https://github.com/raminmh/CfC) содержит исследовательскую реализацию и Apache-2.0 license. CfC/LTC — механизмы динамики состояния, не языковая модель.

[CT-LLM](https://github.com/jiachenwestlake1/CT-LLM) сопровождает ICML 2026 paper [Text Generation as Continuous Latent Dynamics via Reinforcement Learning](https://proceedings.mlr.press/v306/jia26h.html). README заявляет Neural ODE, SFT + RL и варианты 0.4B–2.1B. Однако на момент аудита публичное дерево показывает research code/configuration, но не pretrained checkpoints и не release. README badge/setup classifier заявляют MIT, но явный LICENSE-файл и распознанная GitHub license metadata не обнаружены. До появления проверяемого текста лицензии не включать код в производный продукт.

**Аудиторский вывод:** CT-LLM заслуживает code-level follow-up, но сейчас не является downloadable ready-to-run кандидатом. CfC/LTC подходит для небольшого обучаемого state-transition прототипа, если будет доказана полезность и интеграция.

### LRT как сравнительный архитектурный пример

[Latent Recurrent Thoughts](https://aclanthology.org/2026.findings-emnlp.578/) описывает маленький рекуррентный reasoner, который уточняет латенты перед frozen LLM decoder. Это полезный пример модульной рекурсии, но не подходит в исходном виде, если центральная LLM остаётся замороженным декодером и не участвует в обновлении когнитивного состояния.

## 2.2. Минимальные опровергающие тесты

| Кандидат | Минимальный тест | Что опровергнет идею |
|---|---|---|
| RWKV-7 G1l 1.5B | Сравнить один непрерывный проход с сегментированными вызовами и переносом recurrent state; затем проверить, можно ли обучить внутренний latent transition без внешнего пользовательского токена | State continuation не совпадает с непрерывным проходом; или no-input transition невозможен/неинформативен без существенной модификации |
| CTM | Добавить в отдельном prototype `state_in/state_out`; сравнить reset vs continuation; подать latent projection от языкового encoder | Состояние нестабильно, не сохраняет информацию или не влияет на отложенную задачу |
| Ouro | На reference Transformers захватить состояния после каждого loop; сравнить 1/2/4 pass latency, memory и эффект | Дополнительные loops не дают устойчивого выигрыша либо цена несовместима с ресурсным бюджетом |
| CfC/LTC / CT-LLM | Небольшой synthetic state-transition task с previous-state dependence, ablation, random/frozen baselines и anti-collapse metrics | Состояние схлопывается, становится случайным или не влияет причинно на последующую обработку |
| LRT (comparator) | Сравнить frozen-decoder architecture с интегрированной/shared-state версией | Центр остаётся только frozen decoder, а все внутренние обновления вынесены во вспомогательную модель |

Все тесты — лабораторные прототипы, не доказательства сознания. Для каждого проверять held-out scenarios и representation collapse risk.

## 3. Кандидат 1 — RWKV-7 G1l 1.5B

### Что подтверждено

Официальная модель-карточка [RWKV7-G1l-1.5B-20261031](https://huggingface.co/RWKV/RWKV7-G1l-1.5B-20261031) описывает:
- 1,527,668,736 параметров;
- 24 слоя;
- hidden size 2048 / FFN 8192;
- attention-free recurrent architecture;
- постоянный размер recurrent state;
- recurrent cache continuation в Transformers;
- Base checkpoint с web/code/synthetic/instruction/chat/reasoning данными;
- chat template с multi-turn и tool-call prompts;
- Apache-2.0.

Официальная документация RWKV указывает поддержку RWKV-6/7 в llama.cpp и наличие Windows CUDA пакетов, включая CUDA 12.4+: [RWKV llama.cpp guide](https://wiki.rwkv.com/inference/llamacpp).

Для G1l есть community GGUF-конверсия: [RWKV7-G1l-1.5B-GGUF](https://huggingface.co/shoumenchougou/RWKV7-G1l-1.5B-GGUF). В ней опубликованы:
- Q4_K_M — 0.95 GiB (SHA-256: `fbe32c9df26130d8df18bc452f4c30ea36da53806c1e4f722c65e6cc18c74ac3`);
- Q5_K_M — 1.09 GiB;
- Q6_K — 1.24 GiB;
- Q8_0 — 1.58 GiB;
- FP16 — 2.87 GiB.

Размер файла не является полным RAM/VRAM usage. В карточке GGUF указано, что Q6_K прошёл импорт и генерацию через Ollama 0.33.2; прямой runtime-тест именно через llama.cpp не был частью release check. Поэтому наличие GGUF и структурная проверка не заменяют наш runtime-test.

Модельная карточка G1l содержит тег «12 languages», но проверенная карточка не раскрывает полный список языков и не подтверждает качество русского языка. Не делать вывод о хорошем русском только по этому тегу.

### Более новая версия G1m

На Hugging Face опубликован более новый [RWKV7-G1m-1.5B-20261130](https://huggingface.co/RWKV/RWKV7-G1m-1.5B-20261130). Но его карточка указывает runtime, требующий Linux, специальный `transformers-rwkv` fork, FlashRWKV2/TileLang и один CUDA device; generic Accelerate CPU offload не поддерживается. На карточке указаны English и Chinese, без подтверждения русского.

Поэтому G1m — важный более новый upstream checkpoint для наблюдения, но **не первый кандидат для Windows 10 test**. G1l сейчас практичнее для первого локального теста благодаря GGUF-конверсии и documented llama.cpp/Windows route. Это не утверждение, что G1l качественнее.

### Ключевое ограничение под нашу задачу

Постоянный размер состояния решает проблему роста KV-cache, но не создаёт автономную активность. Штатный causal-LM обновляет состояние при обработке токенов. Между токенами нет автоматического внутреннего мышления.

**Дешёвый опровергающий тест:** сравнить один цельный проход и несколько последовательных вызовов с передачей recurrent cache; подтвердить идентичность/допустимую близость результатов и сохранение состояния. Затем отдельно проверить, может ли модель принимать внутренний learned latent input/transition step без внешнего пользовательского текста. Последнее — исследовательская модификация, не штатная функция RWKV.

Ожидаемая роль: **практический recurrent-LM baseline**, на котором можно тестировать state continuation и адаптацию внутреннего шага.

## 4. Кандидат 2 — Ouro-2.6B-Thinking

### Что подтверждено

Официальный проект [Ouro](https://ouro-llm.github.io/) описывает LoopLM: один shared decoder stack применяется четыре раза. Доступны Base и Thinking checkpoints 1.4B/2.6B; модель использует повторные проходы в латентном пространстве.

Это даёт полезную глубину обработки без хранения четырёх независимых наборов весов. Однако вычислительные проходы выполняются на каждый обрабатываемый токен. Это не самостоятельная активность между внешними входами.

### Runtime и доказательства

- Официальная страница проекта указывает, что vLLM 0.26.0 — последняя версия с native Ouro support; начиная с 0.27.0 поддержку удалили.
- [llama.cpp PR #29823](https://github.com/ggml-org/llama.cpp/pull/29823) на момент проверки (8 декабря 2026) остаётся **open / not merged**.
- PR содержит результаты parity на Ouro-1.4B F16 и некоторые тесты на базовой Ouro-2.6B. Это не является полным end-to-end подтверждением именно Ouro-2.6B-Thinking Q4 на Windows 10 / RTX 4060.
- В PR указано, что четыре loop-прохода существенно дороже одного прохода; cache entries растут с числом loops. Нельзя считать четыре прохода бесплатными.
- Официальная страница перечисляет альтернативные реализации (включая OpenVINO, MLX и chatllm.cpp), поэтому отсутствие merge в llama.cpp не означает полного отсутствия путей запуска. Каждый путь нужно проверять отдельно.

### Ключевое ограничение

Looped reasoning — это не autonomous no-input processing. Ouro интересна как кандидат, который может выполнять несколько внутренних латентных проходов в рамках одного токенного шага. Но нам ещё нужен механизм, который будет обновлять состояние между внешними событиями, сохранять его и интегрировать с последующей когнитивной обработкой.

**Дешёвый опровергающий тест:** сначала получить доступ к состояниям на каждом из четырёх проходов на reference Transformers path; измерить задержку и память для 1/2/4 loops; проверить влияние каждого прохода на отложенных задачах. Не начинать Windows patch build до успешного reference test.

Ожидаемая роль: **кандидат на центральный looped языковой интеллект**, но не готовое решение непрерывности.

## 5. Кандидат 3 — Continuous Thought Machines (CTM)

### Что подтверждено

Официальная реализация [SakanaAI/continuous-thought-machines](https://github.com/SakanaAI/continuous-thought-machines) опубликована под Apache-2.0. В [статье CTM](https://arxiv.org/abs/2505.05522) и коде реализованы:
- внутреннее временное измерение;
- повторяющиеся internal ticks;
- neuron-level temporal processing;
- синхронизация активности как латентное представление;
- использование текущей динамики для предсказаний/действий.

Репозиторий содержит исходный код экспериментов для image classification, mazes, sorting, parity, QAMNIST и RL. Это исследовательская нейронная архитектура, **не готовая языковая модель**.

### Важное замечание после инспекции кода

В стандартном `ContinuousThoughtMachine.forward(x, track=False)`:
- каждый вызов начинает с `start_trace` и `start_activated_state`;
- дальше выполняет заданное количество internal iterations;
- внешний `x` используется для построения attention features;
- stock API не принимает persistent `state_in` и не возвращает полноценный state checkpoint для следующего независимого вызова.

Следовательно, CTM демонстрирует внутренние временные вычисления **внутри forward**, но стандартный код не реализует непрерывный persistent runtime между отдельными forward calls. Для нашей цели нужно адаптировать интерфейс состояния и проверить продолжение state across calls.

### Дешёвый опровергающий тест

В отдельной экспериментальной копии:
1. добавить явные `state_in/state_out` для activated state, trace и необходимых recurrent accumulators;
2. сравнить один длинный forward с несколькими короткими stateful calls;
3. проверить, что reset и continuation дают ожидаемо разные траектории;
4. подать projected latent state от языковой модели вместо изображения/maze features;
5. отключить внешние события на коротком интервале и проверить, остаётся ли динамика устойчивой и функционально полезной, а не просто колеблется или схлопывается.

Ожидаемая роль: **первый прототип интегрированного динамического контура (архитектурный вариант B)**. Это наиболее интересный кандидат для исследования временной динамики, но его связь с языковым интеллектом ещё предстоит создать и доказать.

## 6. Кандидат 4 — CfC / LTC и continuous-time dynamics

[Closed-form Continuous-time Networks](https://www.nature.com/articles/s42256-022-00556-7) и [открытая реализация CfC](https://github.com/raminmh/CfC) дают компактные механизмы динамики скрытого состояния во времени.

Они не являются готовыми языковыми моделями и сами по себе не обеспечивают смысловую когнитивную деятельность. Однако могут быть полезны как обучаемый внутренний контур, который обновляет состояние на основании предыдущего состояния, внутренних сигналов и прошедшего времени.

Отдельно найдено исследование 2026 года [Text Generation as Continuous Latent Dynamics via Reinforcement Learning (CT-LLM)](https://proceedings.mlr.press/v306/jia26h.html) с [официальным открытым репозиторием](https://github.com/jiachenwestlake1/CT-LLM). В README заявлены continuous-time latent dynamics через Neural ODE, две стадии обучения (SFT и RL) и варианты 0.4B–2.1B. На момент проверки репозиторий содержит код/конфигурации, один коммит; готовые pretrained checkpoints или release не обнаружены. Важная лицензионная оговорка: README утверждает MIT, но GitHub API не показывает распознанную лицензию, а LICENSE отсутствует в корневом списке файлов. До появления проверяемой лицензии не использовать код в производном продукте. Это реальный кодовый research candidate, но не готовая модель для скачивания и запуска. Нужно проверить структуру кода, обучение, стабильность и возможность адаптации к Windows прежде, чем тратить ресурсы.

**Дешёвый тест:** обучить небольшой toy transition model на синтетической последовательности событий и проверить, сохраняет ли он причинно релевантную информацию, обновляется ли от internal state/time и не коллапсирует ли в постоянное или случайное состояние. Не называть этот toy test сознанием или полноценным языковым мышлением.

Ожидаемая роль: **компактный интегрированный state dynamics module**, если будет доказана полезность и связь с центральным языковым процессом. Отдельно включить CT-LLM в code audit: [официальный GitHub](https://github.com/jiachenwestlake1/CT-LLM), paper [PMLR 306](https://proceedings.mlr.press/v306/jia26h.html).

## 7. Модульные и распределённые схемы: важный отрицательный пример

В [Latent Recurrent Thoughts (LRT), Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.578/) маленькая рекуррентная сеть формирует латентные мысли для замороженного большого LLM-декодера.

Это помогает исследовать распределённую схему, но **не принимается в таком виде** для AI Girlfriend Next: если центральная LLM заморожена, а внутреннюю работу делает независимая маленькая сеть, это может нарушать наш принцип непрерывного участия центральной когнитивной системы.

Такой модуль допустимо рассматривать только после проверки совместного обучения, общего состояния, обратного влияния, интеграции и того, что он не подменяет центральную модель.

## 8. Критически важный риск: latent representation collapse

Исследование декабря 2026 года [When Continuous Latent Reasoning Fails: A Controlled Study of Representation Collapse](https://arxiv.org/abs/2612.06444) показывает, что скрытые рекуррентные шаги могут:
- терять различия между входами;
- схлопываться в общие направления;
- игнорироваться моделью;
- оставаться неинформативными без отдельного обучающего сигнала для промежуточных latent steps.

Авторы исследовали небольшую GPT-2 на синтетической арифметике, поэтому результаты нельзя без проверки переносить на все архитектуры. Но риск обязателен для наших тестов.

В каждый тест добавить:
- измерение разнообразия latent states;
- ablation внутреннего состояния;
- сравнение с замороженным и случайным state baseline;
- проверку сохранения информации о предыдущем событии;
- причинный тест влияния состояния на дальнейшую обработку;
- отложенные сценарии, не использованные в обучении.

Красивый график изменяющихся hidden states не является критерием успеха.

## 9. Обновлённая траектория после source audit 9 декабря 2026

Первоначальный shortlist ниже был useful для ограниченного обзора, но **больше не является активной очередью прототипирования**. Новая единая траектория находится в [TRAJECTORY_NEURAL_CORE.md](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/TRAJECTORY_NEURAL_CORE.md).

**Выбранное направление:** вариант B — центральная языковая модель, интегрированная с обучаемым временным нейронным контуром и двумя масштабами матричной памяти.

**Основа прототипа:**
- CMM-inspired кратковременная и долговременная матричная память с совместным обучаемым обновлением;
- CfC/LTC-inspired переход состояния по предыдущему состоянию, внутреннему сигналу и elapsed time;
- CTM — источник механики neuron-level temporal processing, не отдельная личность и не самостоятельная LLM;
- двусторонняя связь с языковым представлением, чтобы внутреннее состояние меняло дальнейшую смысловую обработку, а результат языковой обработки менял состояние Core.

### Что теперь является контрольными reference, а не отдельными активными треками

- RWKV-7 — recurrent language baseline для state continuation; штатный токеновый путь не доказывает no-input transition.
- Ouro — looped/deeper processing per token; не автономная деятельность между внешними событиями.
- CTM — temporal neuron mechanism; штатный интерфейс требует external input и переинициализирует внутренний state между вызовами.
- CfC/LTC — temporal transition mechanism, выбранный компонентом основной гипотезы; не когнитивное ядро само по себе.
- CMM — основной архитектурный reference для temporal-memory core, но stock implementation не готова для нашей задачи (см. раздел 10).
- LRT и CT-LLM — related research references, не active implementation path.

### Последовательность

1. **DYN-3:** clean-room temporal-memory prototype с явными STM/LTM, recurrent state, checkpoint/restore и внутренним переходом без внешнего observation.
2. **DYN-4A:** no-input state dynamics, causal controls, anti-collapse и отложенные задачи.
3. **DYN-4B:** двусторонняя интеграция с языковой моделью и доказательство влияния состояния на дальнейшую смысловую обработку.
4. **NC1:** выбор production language model/backend только после понимания интерфейса и необходимых свойств temporal core.
5. **DYN-5:** ресурсная, игровая и длительная проверка.
6. **DYN-6/7:** ADR и отдельная интеграция после успешных gates и отдельного решения пользователя.

### Что пока не делать

- Не возвращаться к широкому поиску большой LLM.
- Не скачивать Qwen4/Qwen3.6 только ради продолжения старого NC1-плана.
- Не запускать длительные GPU эксперименты на ПК пользователя.
- Не копировать код CMM до появления явной лицензии.
- Не менять стабильную AI Girlfriend Next v0.2.1, SQLite schema v2, Production Engine или release assets.
- Не объявлять architecture, internal state или neural activity доказательством субъективного опыта.

**Обновление 9 декабря, после реализации:** clean-room temporal-memory core, CPU training harness и первый synthetic endogenous-goal retrieval experiment уже добавлены в Experiment. Первичные результаты и ограничения находятся в [DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md](DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md). Следующий шаг — проверить масштабирование того же механизма на более сложных задачах и нескольких seed; новый архитектурный поиск и пользовательский GPU пока не нужны.

## 10. Addendum — Continuous Memory Machines (source audit 9 декабря 2026)

### Что обнаружено

[Continuous Memory Machines (CMM)](https://arxiv.org/abs/2610.07907) — работа, опубликованная 6 октября 2026 года. Она предлагает recurrent architecture с раздельными matrix-valued short-term memory (STM) и long-term memory (LTM). Shared Transformer обновляет их совместно и обеспечивает обмен информацией; neuron-level temporal model формирует следующее активное состояние на основе недавней истории.

В официальном [SakanaAI/continuous-memory-machines](https://github.com/SakanaAI/continuous-memory-machines) исходный код разделён на reusable recurrent cells, модельный wrapper и task scripts. README содержит воспроизводимые эксперименты для algorithmic tasks, associative recall, few-shot regression, maze tasks и ImageNet-100. В статье CMM показывает преимущества относительно ряда baselines на этих отдельных задачах. Это свидетельство для memory/recurrent design, а не подтверждение общего интеллекта, языковой компетентности или субъективного опыта.

### Проверка реального кода

Проверены:
- `models/cells/cmm.py`;
- `models/cells/ctm.py`;
- `models/base.py`;
- `conf/model/CMM.yaml`;
- `pyproject.toml`;
- `README.md`;
- GitHub repository metadata и полный file tree.

Наблюдаемая механика:
1. `ContinuousMemoryMachine.initialize_state()` создаёт activated state, STM, LTM и accumulators.
2. `forward(input, state)` требует внешний input-вектор на каждом шаге.
3. Новая активность добавляется в STM; MemoryUpdater совместно обновляет STM/LTM через Transformer.
4. Нейронный temporal model сворачивает STM в новое activated state; Synchronizer обновляет temporal trace.
5. Новый state tuple возвращается наружу для следующего шага.

**Граница применимости:** stock CMM предоставляет recurrent state continuation между шагами, но не отдельную операцию автономного внутреннего обновления без входного observation. LTM matrix в этой реализации — часть передаваемого recurrent state; это не готовая durable autobiographical memory across application restarts. Необходимо разработать свой state checkpoint/restore и внутренний transition path.

### Runtime, весы и лицензия

- CMM — не LLM и не имеет готового языкового пути.
- README указывает, что training outputs, datasets и checkpoints не включены в repository.
- В просмотренном GitHub tree нет pretrained CMM checkpoints или release weights.
- `pyproject.toml` требует Python `>=3.13` и Torch `>=2.6,<2.7`; текущий Workbench ориентирован на Python 3.11. Прямое добавление CMM repository как dependency несовместимо с текущим окружением без отдельного port/adaptation.
- GitHub repository metadata возвращает `license: null`; в корневом tree не найден LICENSE/COPYING file. Поэтому не копировать код или vendor package до выяснения прав. Использовать paper как архитектурный reference и написать собственную реализацию.

### Значение для AI Girlfriend Next

CMM закрывает важный пробел между обычной token-driven recurrence и наивным единым вектором состояния: в ней есть раздельные кратковременная и долговременная матричные памяти и обучаемое совместное обновление. Но для нашей цели недостаёт no-input transition и интеграции с языковым процессом.

Поэтому CMM принимается не как готовое решение, а как архитектурный источник для clean-room prototype. CfC/LTC рассматривается как кандидат на explicit time-dependent transition:
`s(t + Δt) = Fθ(s(t), u_internal(t), Δt)`.
Нужно обучить этот переход сохранять и преобразовывать полезное состояние, а не просто затухать, дрейфовать или сходиться к постоянному attractor.

**Статус:** source audit завершён; CMM добавлена в основную траекторию как reference. Доказательство no-input dynamics, causal usefulness, language integration, Windows resource economy и долговременной устойчивости пока отсутствует.

### Sources

- Paper: https://arxiv.org/abs/2610.07907
- Official code: https://github.com/SakanaAI/continuous-memory-machines
- Official CMM cell: https://github.com/SakanaAI/continuous-memory-machines/blob/main/models/cells/cmm.py
- Official CTM cell: https://github.com/SakanaAI/continuous-memory-machines/blob/main/models/cells/ctm.py
- CfC/LTC paper: https://www.nature.com/articles/s42256-022-00556-7
- Apache-2.0 CfC implementation: https://github.com/raminmh/CfC



## 11. DYN-3 implementation and first no-query result (9 декабря 2026)

После выбора варианта B в Experiment добавлен оригинальный [Temporal Memory Core](../worker/temporal_memory_core.py) с STM/LTM, shared memory transformer, explicit time transition, `advance_observation`, `advance_internal`, checkpoint/restore и context readout. Добавлены [unit tests](../tests/test_temporal_memory_core.py), CPU [training harness](../worker/train_temporal_memory.py) и [отчёт эксперимента](DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md).

На synthetic associative task из четырёх символов и двух уникальных key/value bindings система после записи получает внутренний goal signal только через `advance_internal` и выбирает сохранённое значение без нового внешнего query. В трёх seed accuracy составила 95.9–100% на отложенных эпизодах, против примерно 45–52% для frozen/zero/shuffled controls. При усложнении до восьми символов и четырёх bindings результат снизился до 24–26% при chance 12.5%, с небольшим преимуществом над controls.

Это предварительный proof-of-mechanism для использования внутреннего сигнала в retrieval, не демонстрация самостоятельно возникающих целей, общей когнитивной деятельности или сознания. DYN-3 остаётся открыт: требуются масштабирование, distractors, contradiction update, selective forgetting, длительные переходы, multiple seeds и held-out evaluations. Языковая интеграция не реализована.
