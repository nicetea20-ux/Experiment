# NC1 — обзор кандидатов для долгоживущего центрального Neural Core

**Дата:** 9 декабря 2026  
**Статус:** предварительный исследовательский shortlist; ни один кандидат не выбран.  
**Трек:** NC1 — сравнение inference-моделей, checkpoints и backend. Это не решение DYN о механизме непрерывной деятельности.

## 0. Исправленная постановка задачи

Текущая Qwen3-4B Q4 Ruadapt остаётся только контрольной точкой по двум параметрам:
- приемлемая скорость в обычной и пиковой нагрузке;
- приемлемое качество русского языка.

Она не является целевой моделью, шаблоном размера/архитектуры или желаемым классом для подбора. Это Instruct-модель; сходство с ней не является преимуществом. Её GGUF-паспорт полезен как исторический reference, но не блокирует поиск других архитектур.

Целевая задача — подобрать основу, пригодную для длительной работы в течение пользовательской сессии Windows: центральная модель должна оставаться резидентной, а в тихих периодах система должна выполнять ограниченные полезные внутренние обновления с низкими вычислительными затратами. Она не должна перегревать ПК, мешать обычной работе и играм или требовать постоянной высокой GPU-нагрузки.

«Долго работать» не означает непрерывно генерировать токены или обязательно работать после завершения пользовательской сессии Windows. Резидентность весов, сохранение recurrent/KV state, вычислительная нагрузка и функциональная непрерывность — разные свойства.

## 1. Контрольная точка

| Модель | Что берём как reference | Что не переносим в целевую спецификацию |
|---|---|---|
| Qwen3-4B Q4 Ruadapt (пользовательский GGUF) | Скорость генерации и качество русского языка, оценённые пользователем | Размер 4B, Instruct-посттюнинг, Q4_K_M и архитектурное семейство |

Паспорт пользователя сообщил SHA-256 `e98b746c020b867bbd1786f53e496aa17a453548683f120f14c56451373de5db`. Он отличается от SHA опубликованного файла `Q4_K_M.gguf` в репозитории RefalMachine/RuadaptQwen3-4B-Instruct-GGUF (`1abbf99e0e6d7a7cdb04888807b39da6b5993f02a6bd363aa551ed95e7e088bb`). Следовательно, байтовая идентичность не подтверждена; считать provenance установленным нельзя. Дополнительная атрибуция не должна задерживать NC1.

## 2. Кандидаты первого прохода

Это четыре архитектурно разные Base-линии. Они выбраны не потому, что похожи на Ruadapt, а потому что представляют разные механизмы экономичного состояния и inference.

### A. Qwen3.5-2B-Base — гибрид линейной рекуррентности и attention

- Официальный checkpoint: https://huggingface.co/Qwen/Qwen3.5-2B-Base
- Тип: Base / pretrained; не готовый instruct-собеседник.
- Архитектура сочетает Gated DeltaNet (linear attention/stateful path) с Gated Attention. В конфигурации 2B чередуются три linear/recurrent-блока и один full-attention блок.
- Qwen3.5 позиционируется как многоязычное семейство с широким языковым покрытием; точное качество именно Base-checkpoint на русском должно быть измерено отдельно.
- Лицензия семейства — Apache-2.0.
- Есть сторонние GGUF Q4_K_M-конверсии; это не официальный upstream GGUF, поэтому фиксировать конкретного конвертера, ревизию, hash и parity.
- Текущий код Transformers и актуальная конвертация llama.cpp уже содержат поддержку Qwen3.5. Это не доказывает поддержку в старом llama.cpp b12811 из AI Girlfriend v0.2.1: нужен отдельный smoke-test с точной сборкой.

**Почему в shortlist:** реальная stateful/linear-attention часть сочетается с полноценными attention-блоками. Это потенциально интересный компромисс между рекуррентным состоянием и языковой интеграцией.

**Риски:** Base-модель может требовать специального input serializer и последующего постобучения/адаптации для надёжного диалога и инструментов. Кэшируемое состояние обновляется при обработке токенов; автономное no-input обновление не доказано. Для текстового Neural Core следует отдельно исключить ненужные multimodal-компоненты и проверить реальный footprint.

### B. RWKV7-G1l-1.5B-20261031 — наиболее прямой recurrent language model baseline

- Официальный checkpoint: https://huggingface.co/RWKV/RWKV7-G1l-1.5B-20261031
- Тип: Base / pretrained.
- Архитектура RWKV-7 Goose — attention-free recurrent language model с постоянным размером recurrent state; вычислительная работа на токен не зависит от длины истории так, как у полного attention KV cache.
- Лицензия: Apache-2.0.
- Доступна community GGUF Q4-конверсия: https://huggingface.co/shoumenchougou/RWKV7-G1l-1.5B-GGUF
- Документирован Windows/CUDA путь для RWKV через llama.cpp, но конкретную конверсию, версию runtime, CUDA и параметры надо проверить на нашей машине.
- В карточке не найдено однозначного подтверждения качества русского именно для этого checkpoint. Нельзя выводить его из общей языковой метки или старых RWKV-бенчмарков.

**Почему в shortlist:** самый прямой способ проверить постоянное компактное recurrent state и его продолжение между вызовами.

**Риски:** хороший recurrent cache сам по себе не означает обновление состояния без токенов. Русский язык — обязательный early gate. Нужны точный Windows smoke-test, проверка reset/restore и оценка качества длинного контекста.

### C. Falcon-H1-1.5B-Base — гибрид Mamba + Transformer

- Официальный checkpoint: https://huggingface.co/tiiuae/Falcon-H1-1.5B-Base
- Тип: Base.
- Архитектура сочетает Transformer- и Mamba-компоненты.
- В официальном техническом описании семейства среди языков указаны русский и ещё 17 языков.
- Model card указывает Falcon-LLM License и предлагает inference через Transformers, vLLM или TII llama.cpp library. Это не следует автоматически трактовать как полную совместимость со stock llama.cpp b12811.
- Community GGUF Q4_K_M существует: https://huggingface.co/mradermacher/Falcon-H1-1.5B-Base-GGUF

**Почему в shortlist:** независимый Mamba/SSM-гибрид, у которого русский заявлен явно. Он позволяет сравнить, даёт ли альтернативная state-space архитектура более подходящий профиль, чем RWKV и Gated DeltaNet.

**Риски:** лицензия отличается от Apache и должна быть проверена до любого производного/коммерческого использования. Необходимо установить, какая именно реализация llama.cpp требуется для CUDA/Windows и измерить recurrent-state/cache.

### D. LFM2.5-2.6B-Base — on-device гибрид short-convolution + GQA

- Официальный checkpoint: https://huggingface.co/LiquidAI/LFM2.5-2.6B-Base
- Тип: Base; отдельный постобученный LFM2.5 checkpoint предназначен для agentic workloads, но в этом shortlist Base и post-trained варианты не считаются взаимозаменяемыми.
- Архитектура: 22 double-gated short-convolution blocks и 8 GQA blocks; примерно 2.69B параметров, 131k заявленного контекста.
- В карточке Base перечислены 16 языков, включая русский.
- Семейство специально ориентировано на on-device inference; существует официальный GGUF-репозиторий с Q4_K_M и документацией использования через llama.cpp/Windows.
- Лицензия: LFM Open License v1.0. Это не просто Apache-2.0; есть отдельные условия, в том числе порог годовой выручки для коммерческого лицензирования. Проверить полный текст лицензии перед распространением или коммерческим использованием: https://www.liquid.ai/lfm-license

**Почему в shortlist:** это наиболее явно on-device-ориентированная линия из рассматриваемых, с заявленным русским и гибридными локальными state-механизмами.

**Риски:** Base-чекпойнт не следует считать готовым conversational/agentic интерфейсом; может понадобиться адаптация. Он крупнее по параметрам, чем Qwen3.5-2B и RWKV7-1.5B. Маркетинговые скорости на других CPU/GPU не являются оценкой для RTX 4060.

## 3. Вне основного shortlist: BitNet b1.58-2B-4T

Официальные материалы Microsoft по bitnet.cpp заявляют заметное снижение энергопотребления/ускорение на протестированных CPU и отдельные GPU kernels. Но:
- это отдельный runtime и специализированные kernels, а не обычная Q4-модель в llama.cpp;
- опубликованный checkpoint — post-trained (SFT/DPO), а не Base;
- официальная карточка указывает короткий 4K context и слабое подтверждение неанглийского языкового покрытия;
- опубликованные проценты экономии не являются измерениями на нашем i5.

Поэтому BitNet оставить как **отдельный energy-efficiency reference**, но не основного кандидата Neural Core, пока не найдётся подходящий multilingual Base checkpoint и приемлемый Windows runtime.

## 4. Сравнение по тому, что реально известно

| Кандидат | Механизм состояния | Русский | Base | Runtime / format | Основной вопрос |
|---|---|---|---|---|---|
| Qwen3.5-2B | Gated DeltaNet + Gated Attention | Широкое покрытие семейства; exact Base test нужен | Да | Transformers; third-party GGUF; latest llama.cpp conversion | Даёт ли hybrid state нужную динамику без слишком дорогого цикла? |
| RWKV7-G1l-1.5B-20261031 | Attention-free recurrent state | Exact checkpoint не подтверждён | Да | Transformers; community GGUF; documented llama.cpp Windows path | Насколько хорош русский и можно ли удобно поддерживать persistent state? |
| Falcon-H1-1.5B | Mamba + Transformer | Русский указан в 18-language family coverage | Да | Transformers / vLLM / TII llama.cpp library; community GGUF | Какая реализация стабильна на Windows/CUDA и какова цена состояния? |
| LFM2.5-2.6B | Short convolution + GQA | Русский указан в 16 языках | Да | Official GGUF / llama.cpp / Windows guidance | Насколько Base пригоден после лёгкой адаптации и каков реальный thermal/power profile? |

Таблица не является рейтингом качества или энергопотребления. На данный момент нет сопоставимых измерений этих точных checkpoint на RTX 4060 + Windows 10.

## 5. Ключевое техническое различие: state ≠ autonomous cognition

Эти семейства используют разные механизмы состояния, часть которых может уменьшать рост cache/state относительно полного attention на длинной истории. Но универсального вывода о меньшем энергопотреблении пока нет: стоимость зависит от checkpoint, backend, длины контекста и частоты обновлений. И даже эффективный recurrent/conv state не равнозначен автономному мышлению в тишине.

Для каждого кандидата отдельно проверить:

1. **Resident:** веса/процесс остаются загруженными между событиями; учитывать VRAM, RAM, context cache и фоновые буферы.
2. **Stateful continuation:** recurrent/conv/KV state корректно сохраняется, передаётся между вызовами и изолируется между сессиями.
3. **No-input update:** есть ли обоснованный внутренний state transition, который может происходить без нового пользовательского токена. Если нет — какой минимальный learned latent-input/transition adapter потребуется.
4. **Causal usefulness:** изменившееся внутреннее состояние должно улучшать или менять следующую интерпретацию/прогноз/выбор действия по сравнению с frozen-state, random-state и reset baselines.
5. **Resource cost:** сколько времени, энергии и тепла стоит один полезный update и устойчивая низкочастотная работа.

Наличие recurrent cache, looped passes или постоянно запущенного server не закрывает пункты 3–4.

## 6. План следующей проверки

### Этап NC1-A — дешёвый source/runtime audit
- закрепить точные model IDs, revision, tokenizer, template/serializer, лицензии и provenance;
- проверить официальный путь конвертации GGUF и конкретный backend;
- отдельно проверить, какие runtime доступны на Windows 10 + RTX 4060 и какие требуют fork/patch;
- не скачивать и не держать несколько полных checkpoint в памяти одновременно.

### Этап NC1-B — последовательные локальные smoke tests
Сначала одна модель за раз, одинаковые условия:
- одинаковый контекст (начать с 4K/8K, а не с максимального заявленного окна);
- warm-up, короткая генерация и длинная последовательность;
- resident/peak VRAM и RAM, cache/state size, CPU/GPU utilization;
- latency и tokens/s;
- reset/restore и продолжение состояния между вызовами;
- качество русского на одинаковом наборе задач;
- наблюдение температуры и энергопотребления в quiet и active workload.

Только после дешёвого smoke-test имеет смысл длительный прогон. Не запускать одновременно две тяжёлые модели.

### Этап NC1-C — сравнение долгой низкоинтенсивной работы
Снять baseline ПК без модели, затем по одной конфигурации:
- резидентные веса при почти нулевой активности;
- небольшие внутренние обновления с заданной частотой;
- длинная активная сессия;
- конкурирующая foreground-нагрузка и игра;
- температура, W/kWh, FPS и frametime;
- проверка роста памяти/cache и утечек.

Целевые лимиты не назначать из головы: сначала измерить baseline, затем согласовать безопасный бюджет. Если модель работает только за счёт выгрузки весов в тихом режиме, это не считается прохождением требования.

## 7. Предварительный вывод

**Кандидатный shortlist сформирован, победителя нет.**

- RWKV7-G1l — наиболее прямой тест компактного постоянного recurrent state.
- Qwen3.5-2B-Base — сильный гибридный кандидат, сочетающий linear/stateful path с attention.
- LFM2.5-2.6B-Base — особенно интересен как on-device-ориентированная линия с русским языком.
- Falcon-H1-1.5B-Base — дополнительный Mamba/Transformer контроль с явно заявленным русским.

Следующий рациональный шаг — закончить runtime/license/provenance audit по этим четырём и подготовить последовательный smoke-test, а не выбирать модель по размеру GGUF или заявленной скорости из чужого benchmark. Ruadapt остаётся только контрольной точкой русского языка и кратковременной производительности.

## 8. Основные источники

- Qwen3.5-2B-Base: https://huggingface.co/Qwen/Qwen3.5-2B-Base
- Qwen3.5 Transformers implementation: https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3_5
- Qwen3.5 GGUF conversion examples: https://huggingface.co/vultr/Qwen3.5-2B-Base-GGUF
- RWKV7-G1l-1.5B-20261031: https://huggingface.co/RWKV/RWKV7-G1l-1.5B-20261031
- RWKV7-G1l community GGUF: https://huggingface.co/shoumenchougou/RWKV7-G1l-1.5B-GGUF
- Falcon-H1-1.5B-Base: https://huggingface.co/tiiuae/Falcon-H1-1.5B-Base
- Falcon-H1 technical overview: https://falcon-lm.github.io/blog/falcon-h1/
- Falcon-H1 community GGUF: https://huggingface.co/mradermacher/Falcon-H1-1.5B-Base-GGUF
- LFM2.5-2.6B-Base: https://huggingface.co/LiquidAI/LFM2.5-2.6B-Base
- LFM2.5 GGUF: https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF
- LFM Open License v1.0: https://www.liquid.ai/lfm-license
- BitNet b1.58-2B-4T: https://huggingface.co/microsoft/bitnet-b1.58-2B-4T
- bitnet.cpp: https://github.com/microsoft/BitNet
- DYN-1 architecture review: https://github.com/nicetea20-ux/Experiment/blob/main/docs/DYN1_PRELIMINARY_ARCHITECTURE_REVIEW.md
- DYN plan: https://github.com/nicetea20-ux/Experiment/blob/main/docs/CONTINUOUS_CENTRAL_MODEL_RESEARCH_PLAN.md
