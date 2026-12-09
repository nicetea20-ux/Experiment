# NC1 — поиск центральной модели высокой ёмкости с экономичным inference

**Дата:** 9 декабря 2026  
**Статус:** пересмотренная постановка и предварительный shortlist; победителя нет.  
**Трек:** NC1 — выбор модельного семейства, checkpoint и inference backend.  
**Связанные треки:** DYN проверяет непрерывную центральную динамику; NC1 не подменяет DYN.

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

### A. Qwen3.5-35B-A3B-Base — главный архитектурный ориентир первого прохода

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

### B. Qwen3.6-35B-A3B — более новый post-trained родственник для сравнения

- Официальный checkpoint: https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- 35B total / 3B activated; та же общая гибридная схема Gated DeltaNet + MoE + Gated Attention, 256 experts, 8 routed + 1 shared; checkpoint проходит pre-training и post-training.
- Модель ориентирована на агентное программирование, repository-level reasoning и сохранение thinking context; license Apache 2.0.
- Официальный GGUF-репозиторий ggml-org предоставляет Q4_K_M около 20.5 GB, отдельно есть MTP Q4_0 около 1.06 GB: https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF
- Официальная карточка: https://huggingface.co/Qwen/Qwen3.6-35B-A3B

**Роль в исследовании:** сравнить архитектурно близкий post-trained checkpoint с Qwen3.5-35B-A3B-Base. Это позволит разделить вклад самой архитектуры/ёмкости и вклад post-training. Не называть его Base: опубликованный Qwen3.6 checkpoint — post-trained. Русское качество exact checkpoint всё равно тестируется, а не выводится из общего бренда Qwen.

### C. NVIDIA Nemotron 3.5 Lightning 30B-A3B-Base — наиболее интересный Mamba/MoE кандидат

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

### D. Gemma 4 26B-A4B — high-capacity MoE Base для сравнения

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

### E. gpt-oss-20B — низший по ёмкости, но полезный memory/performance control

- Официальная модель: https://huggingface.co/openai/gpt-oss-20b
- 20.9B total / 3.61B active; MXFP4 checkpoint 12.8 GiB.
- Apache 2.0; post-trained reasoning model с регулируемой reasoning effort и tool use.
- OpenAI указывает возможность запуска на системах с 16 GB памяти, но это не означает, что одновременно останется ресурс для Windows, игры, KV cache и прочих процессов.
- Архитектурная документация: https://deploymentsafety.openai.com/gpt-oss/architecture
- Официальное объявление: https://openai.com/index/introducing-gpt-oss/

**Роль:** нижняя граница сравнения high-capacity MoE на более реалистичном для текущей памяти весовом footprint. Это post-trained модель, не Base; официальный training description указывает в основном English text data. Русское качество и длительный режим требуют отдельного теста. Это не основной DYN-кандидат: обычная MoE/Transformer сама по себе не даёт persistent recurrent update.

### F. GLM-4.7-Flash — дополнительный MoE reference, не приоритетный кандидат

- Официальная модель: https://huggingface.co/zai-org/GLM-4.7-Flash
- 30B-A3B MoE; MIT; ориентирована на reasoning, coding и agentic tasks.
- Официальная metadata перечисляет English и Chinese; поддержка русского не подтверждена.
- Community GGUF Q4_K_M около 18.9 GB: https://huggingface.co/axteam/GLM-4.7-Flash-GGUF
- Официальная локальная инструкция ориентирует на vLLM/SGLang; GGUF — сторонняя/конвертированная ветка.

**Роль:** benchmark/reference по agentic quality и sparse MoE. Из-за неподтверждённого русского, отсутствия рекуррентного механизма и тяжёлого веса не ставить впереди Qwen/Nemotron/Gemma.

## 3. Сравнение по архитектурной применимости

| Кандидат | Total / active | Модельный профиль | Stateful архитектура | Q4 / доступный файл | Главный риск |
|---|---:|---|---|---:|---|
| Qwen3.5-35B-A3B-Base | 35B / 3B | Base, Apache | Gated DeltaNet + Attention + MoE | Q4_K_M ~21.2 GB; IQ4_XS ~18.9 GB | весовой footprint и необходимость адаптации Base |
| Qwen3.6-35B-A3B | 35B / 3B | Post-trained, Apache | Gated DeltaNet + Attention + MoE | Q4_K_M ~20.5 GB + MTP file | весовой footprint; post-trained не равен Base |
| Nemotron 3.5 Lightning Base | 30B / 3B | Base, OpenMDW | Mamba-2 + MoE + Attention | Base quant не подтверждён; post-trained GGUF крупнее | Windows/RTX4060 runtime, Russian post-training gap |
| Gemma 4 26B-A4B | 25.2B / 3.8B | Base, Apache | MoE + attention; no recurrent path documented | Q4_K_M ~16.8 GB | общий memory headroom и необходимость state circuit |
| gpt-oss-20B | 20.9B / 3.61B | Post-trained, Apache | MoE Transformer; no recurrent path documented | MXFP4 checkpoint 12.8 GiB | Russian quality and remaining RAM for Windows/game |
| GLM-4.7-Flash | 30B / 3B | Post-trained, MIT | MoE Transformer; no recurrent path documented | Q4_K_M ~18.9 GB | Russian not listed; backend/weight fit |

Эта таблица не является рейтингом интеллекта. Параметры, active parameters, file size, runtime и architecture-specific state — разные измерения.

## 4. Соответствие трём архитектурным семействам Skills.md

**A. Единая recurrent/looped/high-capacity model**
- Главные кандидаты: Qwen3.5-35B-A3B-Base и Nemotron 3.5 Lightning Base.
- Qwen сочетает Gated DeltaNet, Gated Attention и MoE. Nemotron сочетает Mamba-2, MoE и Attention.
- Нужно проверить, как их recurrent state сохраняется/обновляется между вызовами и можно ли создать внутренний state transition без внешнего пользовательского события.

**B. Центральная мощная модель + интегрированный нейронный контур**
- Gemma 4 26B-A4B Base, gpt-oss-20B или другая высокоёмкая MoE может быть центральным языковым интеллектом.
- К ней может быть интегрирован обучаемый recurrent/continuous-time circuit (например, CTM/CfC/LTC или другой механизм из DYN shortlist).
- Это не должна быть независимая маленькая LLM, изображающая непрерывность. Нужны совместное состояние, двустороннее влияние и причинные тесты.

**C. Распределённая когнитивная архитектура**
- Не исключать в пользу одной MoE по умолчанию.
- Если несколько нейронных/модельных компонентов дают лучшую интеграцию и полезную динамику, исследовать их как единый Core с общим состоянием и контролируемым ресурсным бюджетом.
- Не превращать C в несвязанный набор агентов с независимыми целями.

MoE — метод условного выделения вычислений, а не готовая теория непрерывной когнитивной деятельности. Даже крупная MoE не становится автономной системой только потому, что у неё много экспертов.

## 4.1. Что уже есть в нашем llama.cpp b12811

Проверка точного upstream source tag b12811 (nightly от 27 ноября 2026 года) показала важное: в этом build уже определены архитектуры QWEN35, QWEN35MOE и GEMMA4, а в серверной документации присутствуют параметры:
- --cpu-moe — держать все MoE weights на CPU;
- --n-cpu-moe N — держать MoE weights первых N слоёв на CPU;
- --moe-cache-mib N — выделить GPU expert cache для MoE-экспертов, оставленных на CPU.

Следовательно, нельзя считать Qwen3.5/Gemma 4 и смешанное CPU/GPU размещение заведомо несовместимыми с нашим существующим b12811. Поддержка архитектур и флаги подтверждены в source tag, но реальный GGUF/CUDA inference, стабильность, скорость и корректность на RTX 4060 ещё не запускались. Не путать наличие флагов с гарантией комфортной работы. Текущая upstream-линия на 7 декабря достигла b13046; более новые изменения отдельно улучшали MoE expert cache и direct-I/O чтение экспертов. Production не обновлять; сравнение b12811 с отдельной актуальной Workbench-сборкой — отдельная исследовательская задача.

Текущая upstream-линия уже продвинулась до b13046 на 7 декабря 2026 года; в более поздних изменениях отдельно дорабатывались MoE cache и чтение экспертов. Production v0.2.1 не обновлять. Для исследования можно сравнить существующий b12811 и отдельный portable Workbench build на свежем upstream, предварительно зафиксировав точный commit и проверив регрессию. Источники:
- https://github.com/ggml-org/llama.cpp/blob/b12811/common/arg.cpp
- https://github.com/ggml-org/llama.cpp/blob/b12811/tools/server/README.md
- https://github.com/ggml-org/llama.cpp/blob/b12811/gguf-py/gguf/constants.py
- https://github.com/ggml-org/llama.cpp/releases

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
- активные параметры уменьшают вычисления, но не размер полного набора доступных весов.

Предварительная оценка:
- **Gemma 4 26B-A4B Q4** — самая близкая к потенциальной проверке на 24GB combined, но заявленные 16–18GB уже не включают KV cache. Нужны короткий контекст, грамотный split и проверка запаса при игре. Нельзя обещать game coexistence.
- **gpt-oss-20B MXFP4** — лучший нижний memory reference; official 12.8 GiB checkpoint и claim for 16GB machines, но остаётся мало запаса на 16GB RAM, а русский не подтверждён.
- **Qwen3.5-35B-A3B-Base Q4** — архитектурно сильнее для stateful route, но 21GB весов без KV требует крайне напряжённого split; Q3/Q4-IQ уменьшают footprint ценой качества. Нельзя считать его практически резидентным на текущей машине без измерения.
- **Qwen3.6-35B-A3B Q4** — около 20.5GB weights plus optional MTP file; аналогичный memory blocker.
- **Nemotron 3.5 Base** — Base quantization and consumer Windows runtime не зафиксированы; community post-trained quants слишком велики для уверенного допуска.
- **GLM-4.7-Flash Q4** — примерно 18.9GB before KV/runtime; Russian support not verified.

На текущем этапе нельзя назначать 30B MoE «комфортной на CPU» только по числу активных параметров. Точная скорость зависит от CPU, memory bandwidth, backend, expert placement и transfers. Точная модель процессора пользователя ещё не зафиксирована.

## 7. Правильный следующий порядок NC1

### NC1-A — сравнить exact Base/post-trained checkpoints и architecture
1. Приоритетно сверить Qwen3.5-35B-A3B-Base против Qwen3.6-35B-A3B post-trained sibling.
2. Провести source/quant/runtime/license audit Nemotron 3.5 Lightning Base, особенно русскоязычный pre-training vs post-training и Windows/RTX4060 support.
3. Проверить Gemma 4 26B-A4B Base как более реалистичный memory candidate.
4. Оставить gpt-oss-20B как более компактный MoE capacity baseline; GLM-4.7-Flash — только дополнительный reference из-за языкового пробела.

### NC1-B — отфильтровать по памяти до скачивания больших весов
- Получить реальные размеры конкретных checkpoint/quant и контекстных буферов.
- Спроектировать placement: какие веса в VRAM, какие в RAM, что происходит с неактивными expert blocks, когда нужна подкачка и возможен ли устойчивый pinned/working set.
- Не загружать полные файлы на ПК пользователя, пока расчёт не показывает реалистичный RAM/VRAM headroom.
- Предпочитать качественный 4-bit/4-bit-like вариант; не снижать до Q2/Q3 только ради запуска, если качество central intelligence становится неприемлемым.

### NC1-C — sequential smoke tests
- Проверять одну модель за раз и с одинаковым context/test corpus.
- Качество русского языка и сложных когнитивных задач сравнивать с Ruadapt reference, но не ожидать идентичного размера/стиля.
- Измерить resident/peak memory, tokens/s, latency, CPU/GPU, temperature, energy и memory paging.
- Отдельно проверить короткий quiet update loop и активную фазу.
- Только потом проводить длительный прогон и game-coexistence.

### DYN follow-up — не смешивать с NC1
После model/backend shortlist провести causal proof: state continuation, no-external-event internal update, frozen/random controls, held-out tasks и влияние на последующую обработку. MoE expert routing, MTP или thinking tokens сами по себе не проходят этот gate.

## 8. Вывод на данный момент

**NC1 должен быть направлен на высокоёмкие sparse MoE и гибридные MoE/SSM/linear-recurrent модели, а не на микромодели 1.5–2.6B как целевые решения. Победителя нет.**

Самый интересный прямой кандидат по сочетанию Base-checkpoint, total/active capacity и Gated DeltaNet — Qwen3.5-35B-A3B-Base. Самый интересный альтернативный recurrent hybrid — Nemotron 3.5 Lightning Base (Mamba-2 + MoE), но у него серьёзные языковые и runtime gaps. Gemma 4 26B-A4B Base — возможный компромисс по memory footprint, если будет доказан качественный русский и интегрируемая state circuit. gpt-oss-20B — более компактная control MoE, не целевая DYN architecture.

Первое инженерное ограничение, которое предстоит честно проверить, — не активный FLOP count, а возможность удерживать весь необходимый экспертный набор/working set и состояние в памяти с достаточным резервом для Windows и foreground workload.

## 9. Источники

### Qwen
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
