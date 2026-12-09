# NC1 — поиск центральной модели высокой ёмкости с экономичным inference

**Дата:** 9 декабря 2026  
**Статус:** пересмотренная постановка и предварительный shortlist; победителя нет.  
**Трек:** NC1 — выбор модельного семейства, checkpoint и inference backend.  
**Связанные треки:** DYN проверяет непрерывную центральную динамику; NC1 не подменяет DYN.

**Текущий статус 10 декабря 2026:** по канонической [TRAJECTORY_NEURAL_CORE.md](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/TRAJECTORY_NEURAL_CORE.md) общий DYN-3 gate остаётся открытым из-за distractor failure; узкий DYN-4A gate пройден; DYN-4B-1 на Qwen3-1.7B-Base/HF архивирован как отрицательный pilot. Ближайший активный gate — DYN-4B-2: identity lock локального GGUF и no-training feasibility точного llama.cpp b12811. NC1 не блокируется старым DYN-4B-1 и ведётся как ограниченный rolling review: разрешены source/identity/architecture/runtime audits уже имеющихся кандидатов (не более 3–5 обоснованных моделей). Полный memory/I/O preflight, загрузки больших весов и GPU smoke tests пока не запускать; они требуют завершённого static screen, консервативной оценки ресурсов и отдельного согласия пользователя. Этот документ хранит bounded shortlist, а не утверждает победителя.

## 0. Исправленная постановка

Предыдущий NC1-проход ошибочно сместил поиск к компактным моделям 1.5–2.6B, ориентированным на низкие требования к запуску. Этот shortlist **не соответствует уровню задачи** и больше не является основным направлением выбора. Такие модели допустимы только как вспомогательные технические baseline, но не как предполагаемая замена центрального интеллекта.

Цель — не получить максимально быстрые ответы и не найти модель, похожую на текущую Ruadapt. Требуется достаточно мощная центральная модель/нейронная система, способная стать смысловым ядром целостной когнитивной архитектуры: интерпретировать события, поддерживать цели и устойчивое состояние, рефлексировать, учиться на собственном опыте, пересматривать убеждения и самостоятельно выполнять внутренние задачи.

Аппаратная граница — Windows 10, RTX 4060 8 GB VRAM, RAM 16 GB, Intel Core i5; тот же компьютер должен оставаться пригодным для игр и обычной работы. Нужна длительная резидентная работа без перегрева, неприемлемого энергопотребления, paging-тормозов и монополизации ПК. В тихом режиме вычислительная нагрузка может быть низкой, но центральная модель/система и её состояние не должны штатно выгружаться или заменяться независимой маленькой моделью.

Текущая Qwen3-4B Q4 Ruadapt — **только reference** по двум пользовательски подтверждённым параметрам: приемлемая скорость и качество русского языка. Её 4B, Instruct-посттюнинг, Q4 и runtime не являются целевыми требованиями.

## 1. Что на самом деле даёт MoE — и чего не даёт

Mixture-of-Experts позволяет иметь значительно больше общих параметров, чем активируется при обработке одного токена. Это потенциально даёт больший параметрический/экспертный резерв при вычислительной стоимости, ближе к числу активных параметров.

Но нужно различать:

1. **Total parameters** — общая ёмкость весов всех экспертов.
2. **Active parameters per token** — приблизительная вычислительная работа, задействованная на токен.
3. **Resident memory** — память, необходимая, чтобы веса были доступны без постоянной выгрузки/подкачки.
4. **Memory bandwidth / expert routing** — стоимость чтения выбранных экспертов; низкое число активных параметров не устраняет перемещения весов.
5. **KV/recurrent state, runtime buffers и context** — дополнительная память поверх весов.

Активные 3B не означают, что 30–35B модель можно загрузить так, будто у неё всего 3B весов. Если эксперты не помещаются в RAM/VRAM, runtime может использовать CPU offload, mmap или дисковую подкачку, но это способно заметно увеличить задержки, нагрузку на память и I/O. VRAM и RAM также нельзя считать одной свободной 24-гигабайтной областью: размещение зависит от backend, слоёв, transfer и приложений, которые уже используют ресурсы.

Следовательно, MoE — важнейшее направление NC1, но его энергоэффективность, длительная устойчивость и скорость на нашей машине должны быть измерены. Заявления «скорость как у 3B» не являются гарантией комфортной работы на RTX 4060.

## 2. Кандидаты, которые действительно соответствуют новому уровню поиска

### A. Qwen4-35B-A3B — приоритетный high-capacity hybrid MoE кандидат

- Официальная модель: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Тип: Pre-training + Post-training; не Base-only. Лицензия Apache 2.0.
- Основная языковая модель: 35B параметров, около 3B active per token; дополнительно 20B n-gram / PLE embeddings и 2B MTP. В карточке отдельно перечислены эти компоненты.
- 40 слоёв: на каждые четыре слоя три Gated DeltaNet + MoE и один Qwen Sparse Attention + MoE. 256 экспертов, 8 routed + 1 shared; native context 1,048,576.
- Архитектурно это особенно интересное сочетание: высокоёмкая sparse MoE модель плюс recurrent/linear Gated DeltaNet в 3/4 слоёв и sparse attention в остальных. N-gram PLE — крупная обученная lookup-таблица; это не само по себе изменяемое автономное когнитивное состояние.
- Официальный GGUF: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF. Q4_K_M — 32.9 GB, Q2_K — 27.9 GB; MTP Q4_0 sidecar — 1.09 GB. PLE weights используют IQ4_NL.
- Ключевой механизм: при стандартном lazy-mode auto PLE n-gram table лениво отображается с диска и не обязана быть резидентной целиком в RAM. Это снижает RAM pressure, но делает работу зависимой от дискового чтения и cache behavior. Нельзя считать 20B PLE «бесплатными»: реальная latency/IO на SATA SSD обязана быть измерена.
- Официальный GGUF README: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
- PR llama.cpp #33626 добавил полноценные правки для 40-layer Qwen4 35B: Qwen4Moe/Qwen4 model aliases при конвертации, отдельный 40-layer model type, tokenizer qwen4 и другие исправления. Он слит 3 декабря 2026 года: https://github.com/ggml-org/llama.cpp/pull/33626
- Поэтому production runtime AI Girlfriend v0.2.1 (llama.cpp b12811, tag commit от 27 ноября) нельзя считать полностью совместимым с этим точным Qwen4 checkpoint. В b12811 уже есть часть qwen4exp кода под предшественник Qwen3.8 48-layer, но Qwen4-specific fixes из #33626 отсутствуют. В tag b13046 (commit 90cbf22, 7 декабря) они уже присутствуют. Для Qwen4 нужен отдельный исследовательский build на post-#33626 commit; production v0.2.1 не обновлять.
- В официальной карточке не найдено явного подтверждения Russian в списке supported languages. Поэтому русский язык у exact Qwen4 checkpoint не считается гарантированным и должен пройти ранний, одинаковый с Ruadapt reference языковой gate.
- Official model card/config: https://huggingface.co/Qwen/Qwen4-35B-A3B

**Почему это приоритет:** среди найденных кандидатов это один из самых прямых вариантов большой модели с 3B active compute и встроенным Gated DeltaNet state path, без необходимости самим собирать её центральную языковую часть.

**Ограничения:** Q4 GGUF файл 32.9GB не отражает resident RSS полностью, поскольку PLE table лениво читается с диска. Но main weights, expert working set, KV, runtime buffers и игра всё равно требуют памяти. Нет оснований объявлять модель пригодной для 16GB RAM. Русское качество exact checkpoint ещё нужно сравнить с Ruadapt. DeltaNet state обновляется при обработке токенов; автономное полезное обновление в тишине не доказано.

#### Внешнее локальное измерение — важно, но не переносить напрямую

В публичном тестовом отчёте от 5 декабря 2026 Qwen4 Q4_K_M запускалась на RTX 4060 Laptop 8GB с llama.cpp b12977. В конфигурации с 32 CPU expert layers и GPU expert cache 2.3GB автор получил около 33.8 tokens/s на короткой и длинной chat-постановке; в другом тесте 64K input было 37.2 tokens/s. Но машина имела Intel i7-13620H, 61GiB RAM, быстрый Samsung 990 Pro NVMe и Ubuntu. В длинной session-проверке process-tree RSS достигал около 23GiB, VRAM около 7.3GiB, температура 66°C и мощность 65W. Это доказывает, что 8GB GPU сами по себе не исключают Qwen4; это НЕ доказывает запуск с 16GB RAM, SATA SSD, менее мощным i5 и одновременной игрой. Источник и команды: https://gist.github.com/akynte/4f252e4a9fa3e152f7351f19c6837fb8

### B. Qwen3.8-Flash-Next — архитектурный upper-bound/reference, не локальный кандидат

- Официальная модель: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- Это experimental preview архитектуры, на которой основан Qwen4; Pre-training + Post-training. Лицензия модели — qwen-community-1.0, не Apache 2.0.
- 125B основных параметров, около 6B active; дополнительно 51B n-gram embeddings и 4B MTP.
- 48-layer architecture: 3 Gated DeltaNet + MoE blocks на каждый Qwen Sparse Attention + MoE layer; 512 routed experts, 10 routed + 1 shared.
- QSA работает по micro-blocks, Gated Residual модифицирует потоки через data-dependent read/write gates. Это очень интересная архитектура для исследования единой high-capacity recurrent/sparse когнитивной модели.
- GGUF от ggml-org: https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF. IQ4_NL около 102GB, Q2_K около 83.1GB, NVFP4 около 129GB; MTP sidecar Q4_0 около 2.2GB и отдельный DFlash draft model.
- В официальной model card нет явного подтверждения русского языка, поэтому русский остаётся отдельной проверкой.
- Тег llama.cpp b12811 уже содержит qwen4exp architecture path для 48-layer Qwen3.8 preview, в отличие от более поздних Qwen4-specific 40-layer conversion changes. Но гигантский GGUF и PLE table делают Qwen3.8 непригодной для резидентной работы на текущей машине при любом разумном размещении.

**Роль:** архитектурный upper-bound и источник идей по Gated DeltaNet + QSA + PLE + Gated Residual, а не модель, которую следует скачивать на ПК NiceTEA.



### C. Qwen3.5-35B-A3B-Base — Base-контроль архитектуры Qwen3.5

- Официальный Base checkpoint: https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base
- Тип: только предварительное обучение (Base), Apache 2.0. Карточка позиционирует его как checkpoint для исследований, in-context experiments и последующей адаптации, а не как готовый чат-ассистент.
- 35B общих параметров, около 3B активных.
- Гибридная структура: 40 слоёв; чередование Gated DeltaNet → MoE и Gated Attention → MoE; 256 экспертов, 8 маршрутизируемых + 1 shared expert на токен.
- Gated DeltaNet даёт линейно-рекуррентный/stateful путь внутри языковой модели, а Gated Attention сохраняет обычный attention-путь. Это особенно ценно для нашей задачи: здесь совмещены большая разреженная модель и архитектурный механизм состояния.
- Контекст 262K native, с заявленным extension выше 1M; MTP — отдельная возможность ускорения, а не доказательство когнитивной непрерывности.
- Community GGUF Base-конверсии существуют. В репозитории mradermacher для exact Base checkpoint указаны Q4_K_M около 21.2 GB, IQ4_XS около 18.9 GB, Q3_K_M около 16.8 GB и Q2_K около 12.9 GB. Конверсия сторонняя, поэтому exact file, imatrix, quantizer, hash и parity надо зафиксировать. https://huggingface.co/mradermacher/Qwen3.5-35B-A3B-Base-GGUF
- Архитектуру, Base-статус и параметрический состав подтверждает официальный model card/config: https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base

**Почему это сильный кандидат:** это не просто MoE с большим числом параметров. Гибрид Gated DeltaNet + Attention даёт наиболее прямой путь исследовать, может ли одна высокоёмкая центральная модель сочетать sparse expert capacity с сохраняемым внутренним state.

**Ограничения:** Q4-веса сами по себе превышают физическую RAM 16 GB. Размещение части модели в 8GB VRAM и части в RAM теоретически возможно, но оставляет ограниченный запас под Windows, KV/state и игру. Более низкая квантизация уменьшает файл ценой качества. State обновляется при обработке токенов; автономное полезное обновление в quiet mode не доказано. Base checkpoint требует отдельной проверки input serializer и возможной адаптации, не следует ожидать готового agentic поведения.

### D. Qwen3.6-35B-A3B — post-trained sibling для сравнения

- Официальный checkpoint: https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- 35B total / 3B activated; та же общая гибридная схема Gated DeltaNet + MoE + Gated Attention, 256 experts, 8 routed + 1 shared; checkpoint проходит pre-training и post-training.
- Модель ориентирована на агентное программирование, repository-level reasoning и сохранение thinking context; license Apache 2.0.
- Официальный GGUF-репозиторий ggml-org предоставляет Q4_K_M около 20.5 GB, отдельно есть MTP Q4_0 около 1.06 GB: https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF
- Официальная карточка: https://huggingface.co/Qwen/Qwen3.6-35B-A3B

**Роль в исследовании:** сравнить архитектурно близкий post-trained checkpoint с Qwen3.5-35B-A3B-Base. Это позволит разделить вклад самой архитектуры/ёмкости и вклад post-training. Не называть его Base: опубликованный Qwen3.6 checkpoint — post-trained. Русское качество exact checkpoint всё равно тестируется, а не выводится из общего бренда Qwen.

### E. NVIDIA Nemotron 3.5 Lightning 30B-A3B-Base — наиболее интересный Mamba/MoE кандидат

- Официальный Base checkpoint: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16
- Тип: pre-trained Base без SFT, RL и distillation; отдельные post-trained и NVFP4 варианты существуют.
- 30B total / 3B active.
- Архитектура: гибрид Mamba-2 + sparse MoE + Attention; 52 слоя, 128 routed experts (top-6) + 1 shared; есть Multi-Token Prediction.
- NVIDIA позиционирует post-trained Lightning как модель для long-running autonomous agents и agentic workflows; официальный контекст заявлен до 1M.
- Официальный model card: https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard
- Technical model spec: https://docs.nvidia.com/nemotron/nightly/nemotron/lightning35/README.html
- Важная языковая оговорка: Base model card сообщает, что pre-training corpus включает English и ещё 19 разговорных языков, но не перечисляет их поимённо. В карточке post-trained deployment variant supported-language list не перечисляет русский. Это не доказывает слабый русский у Base; оно означает, что русский для exact Base checkpoint нельзя считать гарантированным и его нужно проверить ранним gate.
- Runtime-риск: exact Base checkpoint model card перечисляет PyTorch, Megatron-LM и NeMo, Linux и NVIDIA A100 / Blackwell / H100-80GB; RTX 4060 Ada и Windows не указаны. Оптимизированная post-trained release описывает inference через Dynamo/vLLM и серверные GPU. Существует GGUF-путь для семейства, но exact Base GGUF, конверсия, Windows CUDA и RTX 4060 не подтверждены как готовая связка. GGUF-репозиторий семейства: https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF. Следовательно, Nemotron остаётся сильным архитектурным reference, но по текущим официальным материалам не является простым локальным кандидатом для нашей Windows/RTX4060 конфигурации.
- Q4_K_M community-конверсия post-trained варианта указана около 25.5 GB; не подменять ей Base. Для Base нужно отдельно зафиксировать исходный checkpoint и преобразование.

**Почему это сильный кандидат:** Mamba-2 даёт архитектурный stateful path, MoE увеличивает общую ёмкость при 3B активных параметров, а целевые agentic сценарии совпадают с направлением проекта.

**Ограничения:** наиболее серьёзные риски — русский язык, лицензия OpenMDW, целевой runtime/consumer GPU, доступность качественной квантовки именно Base и общий memory footprint. Рассматривать в первую очередь как архитектурно сильный research candidate, а не обещать его запуск на текущем ПК.

### F. Gemma 4 26B-A4B — high-capacity MoE Base для сравнения

- Официальный pre-trained checkpoint: https://huggingface.co/google/gemma-4-26B-A4B
- Отдельный instruction-tuned вариант имеет суффикс -it; не смешивать его с Base.
- 25.2B total / 3.8B active; 128 experts, 8 активных + 1 shared.
- Семейство заявляет более 35 языков «из коробки» и pre-training на 140+ языках; официальный model card прямо уточняет, что приведённые benchmark results в таблице относятся к instruction-tuned моделям. Не переносить эти scores на Base checkpoint. Точное качество русского у Base нужно измерить отдельно.
- Context до 256K, есть multimodal image input и thinking modes. License Apache 2.0.
- Официальная карточка: https://huggingface.co/google/gemma-4-26B-A4B
- Community Q4_K_M GGUF Base около 16.8 GB; этот Base-вариант не имеет готового chat template и требует корректного completion/input formatting: https://huggingface.co/axteam/gemma-4-26B-A4B-GGUF. Опубликованная инструкция просит llama.cpp b8730 или новее; наш b12811 новее, а архитектура GEMMA4 присутствует в его source tag. Но exact model load и CUDA inference на нашем ПК ещё не запускались.
- Поставщик Unsloth оценивает рекомендуемую память для 26B-A4B Q4 примерно в 16–18 GB combined RAM+VRAM до добавления KV cache: https://gemma.ai/deployment/unsloth/

**Почему это сильный кандидат:** высокий total capacity, менее тяжёлый Q4 footprint, 3.8B active, Base checkpoint и широкое multilingual pretraining.

**Ограничения:** на нашем ПК это не автоматически «помещается». Нужен запас под Windows, KV cache, runtime и игру. В архитектуре нет заявленного Mamba/Gated-DeltaNet recurrent path: для целевой непрерывной динамики нужно исследовать вариант B из Skills.md — интегрированный обучаемый neural state circuit, а не считать MoE достаточно само по себе.

### G. gpt-oss-20B — низший по ёмкости, но полезный memory/performance control

- Официальная модель: https://huggingface.co/openai/gpt-oss-20b
- 20.9B total / 3.61B active; MXFP4 checkpoint 12.8 GiB.
- Apache 2.0; post-trained reasoning model с регулируемой reasoning effort и tool use.
- OpenAI указывает возможность запуска на системах с 16 GB памяти, но это не означает, что одновременно останется ресурс для Windows, игры, KV cache и прочих процессов.
- Архитектурная документация: https://deploymentsafety.openai.com/gpt-oss/architecture
- Официальное объявление: https://openai.com/index/introducing-gpt-oss/

**Роль:** нижняя граница сравнения high-capacity MoE на более реалистичном для текущей памяти весовом footprint. Это post-trained модель, не Base; официальный training description указывает в основном English text data. Русское качество и длительный режим требуют отдельного теста. Это не основной DYN-кандидат: обычная MoE/Transformer сама по себе не даёт persistent recurrent update.

### H. GLM-4.7-Flash — дополнительный MoE reference, не приоритетный кандидат

- Официальная модель: https://huggingface.co/zai-org/GLM-4.7-Flash
- 30B-A3B MoE; MIT; ориентирована на reasoning, coding и agentic tasks.
- Официальная metadata перечисляет English и Chinese; поддержка русского не подтверждена.
- Community GGUF Q4_K_M около 18.9 GB: https://huggingface.co/axteam/GLM-4.7-Flash-GGUF
- Официальная локальная инструкция ориентирует на vLLM/SGLang; GGUF — сторонняя/конвертированная ветка.

**Роль:** benchmark/reference по agentic quality и sparse MoE. Из-за неподтверждённого русского, отсутствия рекуррентного механизма и тяжёлого веса не ставить впереди Qwen/Nemotron/Gemma.

## 3. Сравнение по архитектурной применимости

| Кандидат | Total / active (и спец. веса) | Профиль | Stateful архитектура | Q4 artifact | Класс для NC1 |
|---|---:|---|---|---:|---|
| Qwen4-35B-A3B | 35B main / 3B activated in the model card (≈3.8B in the HF launch blog) +20–20.5B PLE +2B MTP | Post-trained, Apache | Gated DeltaNet + QSA + MoE + PLE | Q4_K_M 32.9 GB; PLE lazy-loaded | Приоритетный, но RAM/I/O риск |
| Qwen3.8-Flash-Next | 125B / 6B + 51B PLE + 4B MTP | Post-trained preview, qwen-community-1.0 | Gated DeltaNet + QSA + MoE + PLE | IQ4_NL ~102 GB; Q2_K 83.1 GB | Архитектурный upper-bound, не локальный |
| Qwen3.5-35B-A3B-Base | 35B / 3B | Base, Apache | Gated DeltaNet + Attention + MoE | Q4_K_M ~21.2 GB; IQ4_XS ~18.9 GB | Приоритетный hybrid Base |
| Qwen3.6-35B-A3B | 35B / 3B | Post-trained, Apache | Gated DeltaNet + Attention + MoE | Q4_K_M ~20.5 GB + MTP file | Сильный sibling для сравнения |
| Nemotron 3.5 Lightning Base | 30B / 3B | Base, OpenMDW | Mamba-2 + MoE + Attention | Exact Base quant не подтверждён | Архитектурно сильный, runtime gap |
| Gemma 4 26B-A4B | 25.2B / 3.8B | Base, Apache | MoE + attention; no recurrent path documented | Q4_K_M ~16.8 GB | Вариант B, ближе по memory |
| gpt-oss-20B | 20.9B / 3.61B | Post-trained, Apache | MoE Transformer; no recurrent path documented | MXFP4 checkpoint 12.8 GiB | Lower-memory MoE control |
| GLM-4.7-Flash | 30B / 3B | Post-trained, MIT | MoE Transformer; no recurrent path documented | Q4_K_M ~18.9 GB | Дополнительный reference, язык не подтверждён |

Эта таблица не является рейтингом интеллекта. Параметры, active parameters, file size, runtime и architecture-specific state — разные измерения.

## 4. Соответствие трём архитектурным семействам Skills.md

**A. Единая recurrent/looped/high-capacity model**
- Главные кандидаты: Qwen4-35B-A3B, Qwen3.5-35B-A3B-Base и Nemotron 3.5 Lightning Base.
- Qwen4/Qwen3.8 сочетают Gated DeltaNet, Qwen Sparse Attention, MoE и n-gram PLE; Qwen3.5 сочетает DeltaNet, ordinary Gated Attention и MoE; Nemotron — Mamba-2, MoE и Attention.
- Qwen3.8 — архитектурный reference, а Qwen4 — реальный local inference кандидат при условии memory/I/O preflight.
- Нужно проверить, как recurrent state сохраняется/обновляется между вызовами и можно ли создать внутренний state transition без внешнего пользовательского события.

**B. Центральная мощная модель + интегрированный нейронный контур**
- Gemma 4 26B-A4B Base, gpt-oss-20B или другая высокоёмкая MoE может быть центральным языковым интеллектом.
- К ней может быть интегрирован обучаемый recurrent/continuous-time circuit (например, CTM/CfC/LTC или другой механизм из DYN shortlist).
- Это не должна быть независимая маленькая LLM, изображающая непрерывность. Нужны совместное состояние, двустороннее влияние и причинные тесты.

**C. Распределённая когнитивная архитектура**
- Не исключать в пользу одной MoE по умолчанию.
- Если несколько нейронных/модельных компонентов дают лучшую интеграцию и полезную динамику, исследовать их как единый Core с общим состоянием и контролируемым ресурсным бюджетом.
- Не превращать C в несвязанный набор агентов с независимыми целями.

MoE — метод условного выделения вычислений, а не готовая теория непрерывной когнитивной деятельности. Даже крупная MoE не становится автономной системой только потому, что у неё много экспертов.

## 4.1. Что уже есть в нашем llama.cpp b12811 — точная граница совместимости

Проверен неизменяемый tag commit 00d5c142c8c7c0212d0933afa43ebdccd6ccaa8f от 27 ноября 2026 года, а не только текущее содержимое master.

- В tag присутствуют архитектурные записи QWEN35MOE, QWEN4EXP и GEMMA4; есть MoE placement flags --cpu-moe, --n-cpu-moe, --moe-cache-mib и --lazy-mode.
- Однако QWEN4EXP в b12811 — предшествующий 48-layer path для Qwen3.8-Flash-Next: src/models/qwen4exp.cpp поддерживает case 48. Это не означает полной поддержки Qwen4-35B-A3B.
- PR #33626 был слит 3 декабря 2026 года. Он добавил для Qwen4 35B отдельный 40-layer model type (case 40), aliases Qwen4Moe* / Qwen4* при конвертации, tokenizer qwen4 и прочие исправления: https://github.com/ggml-org/llama.cpp/pull/33626.
- Эти Qwen4-specific изменения присутствуют в tag b13046 (commit 90cbf22e99562f00938dfbc679994686301a49ed, 7 декабря 2026), но отсутствуют в pinned b12811 tag. Следовательно, текущий AI Girlfriend v0.2.1 binary нельзя объявлять Qwen4-compatible только из-за наличия QWEN4EXP enum.
- Qwen3.8 GGUF использует qwen4exp и его 48-layer path, но сам файл около 102 GB IQ4_NL и не является кандидатом для этой машины.
- Qwen3.5-35B/Gemma4 architecture identifiers и MoE offload flags в b12811 присутствуют; exact model load/CUDA performance всё равно не проверяли.

Для Qwen4 требуется отдельный исследовательский build на commit после #33626, например b13046. Не обновлять stable v0.2.1. Source proof:
- b12811 pinned src/models/qwen4exp.cpp: https://github.com/ggml-org/llama.cpp/blob/00d5c142c8c7c0212d0933afa43ebdccd6ccaa8f/src/models/qwen4exp.cpp
- Qwen4 support merge: https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050
- b13046 exact source: https://github.com/ggml-org/llama.cpp/blob/b13046/src/models/qwen4exp.cpp
- b12811 flags: https://github.com/ggml-org/llama.cpp/blob/00d5c142c8c7c0212d0933afa43ebdccd6ccaa8f/common/arg.cpp

## 5. Как проверять именно нашу задачу

Для каждого exact checkpoint проверять пять разных уровней:

1. **Capacity/competence:** общее качество рассуждений, удержание сложной модели мира, рефлексия и обучение; активные параметры не использовать как surrogate-интеллекта.
2. **Resident:** все необходимые веса/эксперты остаются доступны без штатной выгрузки центральной модели; учитывать реальные физические RAM/VRAM, mmap/paging, cache, runtime buffers.
3. **Persistent state:** exact state/cache можно сохранить, восстановить, передавать между циклами и безопасно изолировать между персонажами.
4. **Internal update and causal effect:** внутреннее состояние изменяется на основе предыдущего состояния и внутренних/внешних сигналов; изменение влияет на дальнейшую интерпретацию, цели, прогнозы или действия. Frozen/random/reset controls обязательны.
5. **Long-run economy:** температура, энергия, среднее и пиковое потребление, CPU/GPU, память, paging, FPS/frametime и стабильность длинного запуска.

Проверки no-input update не следует трактовать буквально как «сеть должна вычислять без любого входного сигнала». Допустим внутренний learned latent/state input, если он входит в центральный общий процесс и его обновление имеет causal usefulness. Но обычный heartbeat, таймер или пустая генерация токенов не являются доказательством.

## 6. Ресурсная оценка для нашей машины

Текущая конфигурация — 8 GB dedicated VRAM и 16 GB system RAM. Суммарные цифры 24 GB не равны свободной единой памяти:
- Windows и обычные приложения занимают RAM;
- игра одновременно использует VRAM и RAM;
- KV cache/state и runtime buffers идут поверх весов;
- offloaded эксперты требуют RAM и/или перемещений через PCIe;
- mmap/pagefile может позволить процессу открыться, но не гарантирует устойчивую низкую latency или приемлемый I/O;
- PLE lazy-load уменьшает resident RAM, но создаёт зависимость от скорости SSD и cache hit rate;
- active parameters уменьшают вычисления, но не размер полного набора доступных весов.

Предварительная оценка:
- **Qwen4-35B-A3B Q4_K_M** — 32.9GB file, но 20B PLE table лениво читается с диска. Это меняет расчёт: важнее оценить resident main weights, CPU expert working set, GPU expert cache и фактические PLE disk reads. Независимый тест на RTX 4060 Laptop 8GB получил около 34 tokens/s Q4, но использовал i7-13620H, 61GiB RAM и NVMe; длинная сессия достигла примерно 23GiB process-tree RSS. Этот результат доказывает 8GB VRAM feasibility при большом host RAM, но не переносится на 16GB RAM + SATA.
- **Qwen3.8-Flash-Next** — IQ4_NL GGUF около 102GB, Q2_K около 83.1GB; исключить как local-resident candidate на текущем ПК, сохранить как архитектурный reference.
- **Qwen3.5-35B-A3B-Base Q4** — около 21.2GB без специальной PLE lazy table; сильный recurrent Base, но полный resident footprint/placement остаётся тяжёлым.
- **Qwen3.6-35B-A3B Q4** — около 20.5GB weights plus optional MTP; сравнить с Base, но total weight footprint также высокий.
- **Gemma 4 26B-A4B Q4** — около 16.8GB; самый близкий по raw file size, но это ещё без KV/runtime, и ей может потребоваться integrated state circuit по варианту B.
- **gpt-oss-20B MXFP4** — 12.8GiB weights, lower-memory reference; не имеет собственного persistent recurrent path, русский надо проверить.
- **Nemotron 3.5 Base** — сильный Mamba-2/MoE research candidate, но exact Base quant и supported Windows/RTX4060 runtime не установлены.
- **GLM-4.7-Flash Q4** — примерно 18.9GB; дополнительный reference из-за неподтверждённого русского и отсутствия recurrent path.

Предварительный итог по железу: Qwen4 — главный кандидат для memory-placement preflight, но не объявлен помещающимся. Наиболее релевантный сторонний тест показал, что 8GB GPU хватает при 61GB RAM и NVMe; наш лимит в 16GB RAM и SATA — более жёсткий. Следующий шаг — моделирование memory split до загрузки полного checkpoint и только затем короткий smoke-test, без игры. Game coexistence — отдельный и более строгий gate. Скорость нельзя переносить с чужого i7/NVMe на наш i5/SATA.

## 7. Gated-порядок NC1: source audit сейчас, local resource tests позднее

### NC1-A — bounded exact checkpoint and architecture audit (разрешено в rolling режиме)
1. Приоритетно сверить Qwen4-35B-A3B: exact GGUF composition, PLE lazy-load, 40-layer support в b13046 и фактическое memory layout.
2. Сравнить Qwen4 с Qwen3.5-35B-A3B-Base и Qwen3.6-35B-A3B, отделяя вклад post-training, PLE и архитектуры.
3. Оставить Qwen3.8-Flash-Next как reference по масштабу и QSA/PLE; исключить из локального download plan по размеру.
4. Проверить Gemma 4 26B-A4B Base как candidate for architecture B.
5. Проверить Nemotron 3.5 Base runtime/language and keep gpt-oss-20B as lower-memory MoE control; GLM-4.7-Flash remains secondary.

### NC1-B — memory placement preflight (закрыто до отдельного resource gate и согласия)
- Получить реальные размеры exact checkpoint/quant и контекстных буферов.
- Для Qwen4 разложить память: main model weights / experts on CPU, GPU expert cache, lazy PLE read working set, KV/state, mmap/pagefile, runtime buffers.
- Сделать консервативную оценку с Windows и 16GB RAM; учесть оба SATA SSD, не предполагать NVMe.
- Не скачивать полный Qwen4 GGUF на ПК пользователя, пока модель не показывает реалистичный working set в пределах RAM/VRAM с запасом. Не считать paging/pagefile устойчивой резидентностью.
- Предпочитать качественный 4-bit/4-bit-like вариант; не снижать до Q2 только ради запуска, если качество central intelligence становится неприемлемым.

### NC1-C — sequential local smoke tests (закрыто до прохождения NC1-B)
- Проверять одну модель за раз и с одинаковым context/test corpus.
- Качество русского языка и сложных когнитивных задач сравнивать с Ruadapt reference, но не ожидать идентичного размера/стиля.
- Сначала краткий load/smoke test без игры: resident/peak memory, tokens/s, latency, CPU/GPU, temperature, energy и PLE/expert I/O.
- Отдельно проверить короткий quiet update loop и активную фазу.
- Только после доказательства memory headroom проводить длительный прогон; game-coexistence — последний, более строгий gate.

### DYN follow-up — не смешивать с NC1
После model/backend shortlist провести causal proof: state continuation, no-external-event internal update, frozen/random controls, held-out tasks и влияние на последующую обработку. MoE expert routing, PLE lookup, MTP или thinking tokens сами по себе не проходят этот gate.

## 8. Вывод на данный момент

**NC1 должен быть направлен на высокоёмкие sparse MoE и гибридные MoE/SSM/linear-recurrent модели; победителя пока нет.**

Qwen4-35B-A3B — самый интересный новый кандидат: high-capacity MoE + Gated DeltaNet/QSA + 20B lazy-loaded PLE, но его реальный RAM/I/O профиль может не пройти требования 16GB RAM + SATA и игры. Qwen3.5-35B-A3B-Base остаётся сильным Base-контролем той же hybrid family без гигантской PLE таблицы. Nemotron 3.5 Base — альтернативный Mamba-2/MoE путь, но runtime/language gaps существенны. Gemma 4 26B-A4B Base остаётся вариантом B (large central model + integrated state circuit). Qwen3.8-Flash-Next — архитектурный upper-bound, не локальная цель из-за примерно 102GB IQ4 GGUF. gpt-oss-20B — lower-memory MoE control.

Первое инженерное ограничение, которое предстоит честно проверить, — не active FLOP count, а возможность удерживать полезный expert working set, PLE access и состояние без paging thrash и с достаточным резервом для Windows/foreground workload.

## 9. Источники

### Qwen
- Qwen4-35B-A3B model card: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Qwen4 official GGUF/PLE notes: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
- Qwen4 support PR merged in llama.cpp: https://github.com/ggml-org/llama.cpp/pull/33626
- Qwen3.8 preview model: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- Qwen3.8 GGUF sizes: https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF
- External RTX 4060 8GB Qwen4 field test (with 61GiB RAM): https://gist.github.com/akynte/4f252e4a9fa3e152f7351f19c6837fb8
- Base model card: https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base
- Base config: https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/main/config.json
- Newer post-trained sibling: https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- Base GGUF quantizations: https://huggingface.co/mradermacher/Qwen3.5-35B-A3B-Base-GGUF
- Qwen3.6 official GGUF: https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF

### Nemotron
- Base model: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16
- Technical model card: https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard
- Architecture/spec: https://docs.nvidia.com/nemotron/nightly/nemotron/lightning35/README.html
- GGUF family conversion: https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF

### Gemma
- Official Base: https://huggingface.co/google/gemma-4-26B-A4B
- Q4 GGUF Base: https://huggingface.co/axteam/gemma-4-26B-A4B-GGUF
- Combined-memory guidance: https://gemma.ai/deployment/unsloth/

### Other MoE controls
- gpt-oss architecture: https://deploymentsafety.openai.com/gpt-oss/architecture
- gpt-oss announcement: https://openai.com/index/introducing-gpt-oss/
- GLM-4.7-Flash: https://huggingface.co/zai-org/GLM-4.7-Flash
- GLM-4.7-Flash GGUF: https://huggingface.co/axteam/GLM-4.7-Flash-GGUF
