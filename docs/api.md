# Python API

To finish a run as soon as a verified output is sufficient, pass a synchronous
`stop_when(task_id, output) -> bool` to `engine.run`. It sees typed agent outputs
as nodes finish, including while sibling nodes are still running. A true decision
cancels unfinished tasks, waits for their cleanup and returns the completed
results observed up to that decision. Descendant tasks are skipped. If the
condition never matches, the graph finishes normally. Task failures still
propagate. Cancellation is cooperative, so remote execution or external side
effects require their own cancellation or compensation support.

For changing data, set `Task(cache=True, cache_ttl_seconds=5, ...)` or use
`cache: true` and `cache_ttl_seconds: 5` in a YAML task. The TTL starts when
the agent completes successfully. An expired entry is recomputed on the next
lookup. Concurrent calls already waiting for that computation share its result.
Different TTL policies have separate cache entries.

Call `await engine.run(tasks, cache_scope=scope)` when sharing an engine across
access domains. The caller derives the scope from trusted identity and permission
state before running the graph. The scope partitions both cached results and
in-flight work. Agent authorization is enforced by the caller or the agent.
Omitting the scope uses the engine's default shared partition. A standalone YAML
graph can set `cache_scope` at the root. Omitting TTL keeps the existing LRU behavior.

An agent can return `ArtifactPayload((("status", "ready"), ("body", "…")))`.
On a dependent task, `artifact_fields=(("producer", ("status",)),)` selects
fields from the named dependency before transport. The agent receives a JSON
object as its existing string input. An edge without a selection receives the
complete object. Missing fields and projections on text or latent outputs
raise a graph error. The public run result exposes the complete artifact as JSON.

For externally stored data, return `ArtifactReference("records", "order-42", "rev-2")`
and register `Orchestrator(agents, artifact_readers={"records": read_fields})`.
The async reader receives the reference and the requested tuple of field names,
then returns an `ArtifactPayload`. The adapter owns revision consistency and access
policy. When an edge declares a selection, the coordinator invokes the reader
inside the consuming task's timeout and sends the selected fields over the
configured transport. An edge without a selection receives the reference as JSON.
The reference-producing node exposes the same descriptor in the public run result.

`orchestrator.domain.Task` describes a DAG node with an identifier, agent name, dependencies and optional input. `orchestrator.domain.Message` defines the initial versioned message contract.

`orchestrator.orchestration.Orchestrator(agents)` takes a mapping from agent names to async callables. Each callable receives dependency results in declaration order, followed by the optional task input. Await `run(tasks)` to get results indexed by task identifier. An invalid graph raises `ValueError` before an agent starts. Independent ready tasks run concurrently.

The built-in adapters are deterministic. The baseline CLI benchmark exercises this path locally.

Set `Task.cache=True` or `cache: true` on a YAML task to memoize successful results for the lifetime of the engine. Use it for deterministic, side-effect-free agents. The cache key includes the agent name and ordered inputs. Concurrent matching tasks share a successful computation. Failed and cancelled computations can be retried. The default LRU capacity is 128 entries and can be changed through the Python constructor. Read hits, misses and hit rate from `engine.cache_metrics` or with `orchestrator run graph.yaml --cache-stats`.

Set `Task.timeout_seconds` or the corresponding YAML field to bound an invocation. A timeout cancels the invocation, and the task group cancels other running branches before propagating the failure.

Set top-level `transport: messagepack` in YAML or pass `BinaryLoopback()` as the engine's `transport` to exchange dependency results as a MessagePack batch. Version 1 uses the array `[version, task_id, payload]` per message. The orchestrator requires the original task identifiers in dependency order. The timeout covers transport and agent execution. The default `direct` keeps results in process.

A Python agent may return `LatentPayload(space, vector, fallback)` with a little-endian float32 vector. Version 2 uses `[2, task_id, space, vector, fallback]`. Register async readers by receiving agent in `Orchestrator(latent_readers=...)`. A reader returns decoded text when it accepts the space and vector, or `None` to use the fallback. Receivers without a reader use the fallback. Public graph results expose text, including the fallback of a hybrid result.

Version 3 preserves the same envelope and encodes the vector as a positive little-endian float32 scale followed by signed INT8 values. Use `quantize_int8` and `dequantize_int8` from `orchestrator.transport.quantization`. When no reader is registered for a receiving agent, the orchestrator sends the fallback as a version 1 text message.

`transport: shared_memory` serializes the batch to a named segment, maps it through a separate handle and passes its buffer directly to the decoder. The buffer read requires no intermediate bytes copy. Encoding and materializing the output strings still allocate memory. For a spawned worker, use `SharedMemoryTransport.publish(messages)` as a context manager, send the yielded `SharedBatch` descriptor to the worker, and wait for it to finish reading before leaving the context. The producer owns the segment lifecycle. The CLI opens both handles in the same process.

Start the local gRPC relay with `uv run orchestrator transport-server --port 50051`. Set `transport: grpc` and `grpc_target: "127.0.0.1:50051"` in the graph YAML. The relay validates MessagePack batches on the versioned unary endpoint and returns them unchanged. The client waits for an available slot before sending each batch. Set `grpc_max_in_flight` to change the default of eight concurrent calls. The CLI relay binds to loopback and uses an unencrypted channel.

Set `transport: grpc_stream` with the same target to reuse one stream for the entire graph. Parallel nodes queue for access to that stream, with one unacknowledged batch at a time. The stream closes when the graph exits. Python callers can also use `GrpcTransport.exchange_stream(batches)` with an async iterator and close the iterator with `contextlib.aclosing` when stopping early.

The Compose transport profile binds the relay inside the private container network and publishes no host port. Run `docker compose --profile transport up -d --build --wait transport`, then `docker compose run --rm --build orchestrator run benchmarks/grpc-demo.yaml`.

`orchestrator.orchestration.routing.Cascade` can be registered as an agent. It accepts model callables returning text and confidence, and checks the configured fixed costs against a per-invocation budget before each call. A result below the confidence threshold triggers escalation, subject to the remaining budget.

Use one `ScenarioBudget` per graph run and share it among cascades on the same event loop. Each attempt reserves its configured cost before it starts. Failed and cancelled attempts retain the reservation because the provider may already have billed the call.

Run the deterministic routing example with `uv run orchestrator run benchmarks/routing.yaml`. The model profiles in this example supply fixed confidence values and costs for testing the routing policy.

For an OpenAI-compatible server, set a model profile's `adapter` to `chat_completions`, and set `base_url` to the API prefix (for example, `http://127.0.0.1:8000/v1`) and `model` to the served name. Optional fields are `api_key_env`, `timeout_seconds` and `max_tokens`. The cascade still uses the profile's configured `confidence` and `cost_units`. Set `NO_PROXY` for local endpoints when an HTTP proxy is configured.

A YAML model profile can use `acceptance_pattern` in place of `confidence`. The router scores a full match of the stripped answer as 1 and a mismatch as 0. Choose the pattern to represent a response format. Semantic quality requires an independent reference or validator.

`await ChatCompletions.complete(inputs)` returns the response text and the server-reported prompt and cached-token counts. Each missing counter is exposed as `None`. Calling the adapter directly still returns only text. Prefix reuse is managed by the inference server. Keep the shared part of related prompts in the same order and place request-specific text after it.

### Проверка ответа каскада по входным данным

`Cascade(..., verify=validator)` принимает синхронный предикат `(inputs, answer) -> bool`. Ответ малой модели принимается при достижении порога уверенности и успешной проверке. При отказе предиката каскад проверяет бюджет и вызывает большую модель. Если её ответ тоже отклонён, каскад поднимает `VerificationFailed` из `orchestrator.orchestration.routing`. Предикат получает те же входы, что модели, и может сверить ответ с доверенными структурированными полями.

### Кэширование выводов по ревизиям

Для Python API укажите `cache=True, cache_by_revision=True` на задаче с `artifact_fields`. При повторе движок проверяет ключ до чтения хранилища, транспорта и вызова агента. Ключ учитывает исходные зависимости, выборки и ревизии. Режим предполагает неизменность содержимого в пределах ревизии и детерминированную обработку. Используйте отдельный `cache_scope` для каждой области доступа и TTL, если разрешения могут меняться в пределах области.

### Командный запуск

`orchestrator.orchestration.team.run_team(goal, coordinator, workers)` принимает цель, координатора и отображение идентификаторов исполнителей в асинхронные функции. Координатор последовательно вызывается для планирования и итоговой сводки. План представляет JSON-массив объектов `id`, `agent`, `task` и `dependencies`. Исполнитель получает JSON с целью, поручением, общим планом и результатами заявленных зависимостей.

Локальная панель использует `GET /api/team` для состава команды и `POST /api/run` с полями `goal`, `coordinator` и `workers` для запуска. Статический интерфейс поставляется в wheel. Профили моделей и адрес провайдера задаются при запуске сервера.

### Планирование по готовности и отчёт об остановке

`await engine.run(tasks, schedule="ready")` запускает вершину сразу после завершения её зависимостей. В YAML укажите `schedule: ready` на верхнем уровне. Командный запуск использует этот режим. Прежние графы по умолчанию используют волновое расписание.

Совместно с `stop_when` можно передать `on_stop=reports.append`. После завершения отмены callback получает `StopReport` с идентификатором и типизированным результатом, подтвердившим остановку, а также списками `skipped` и `started_without_result`. Первый список содержит задачи, для которых планировщик не создал вызов. Второй содержит запланированные задачи без принятого результата. Отмена локальной задачи кооперативная, поэтому работа и тарификация на удалённой стороне зависят от адаптера и провайдера.

## Предпросмотр оценки оснований

В `POST /api/evidence` передайте `preview: true` и карту `source_revisions` вместе со снимком `evidence`. Ответ `trace.revision_impact` показывает для каждого вывода:

- `previous_basis` — источники выбранного основания до исключения устаревших записей.
- `current_basis` — источники достаточного основания после исключения.
- `invalidated_basis` — устаревшие источники из прежнего основания.
- `recheck_sources` — источники, запланированные для первой попытки восстановления.

Поле `recovery.tasks` содержит узлы этой попытки с транзитивными зависимостями. Предпросмотр не вызывает исполнителей. Пустой `current_basis` означает, что на момент предпросмотра вывод не подтверждён.

`strategy` в теле запроса переопределяет `evidence.strategy` зарегистрированного сценария:

| Значение | Как выбирается ветвь |
| --- | --- |
| `current` | Исторический режим по умолчанию. Для каждого вывода берётся основание с минимумом задач, затем ветви объединяются. |
| `independent` | Для каждого вывода независимо минимизируется взвешенная стоимость ветви, затем выбранные задачи объединяются. |
| `joint-static` | Совместный поиск минимизирует стоимость объединения задач. Альтернативы с несовместимыми ожидаемыми значениями одной проверки исключаются из совместных планов. |
| `joint` | Совместный режим может сначала выполнить общую проверку с конфликтующими требованиями, затем использовать полученное значение для нового выбора. |
| `risk-aware` | На первом раунде сравнивает независимый выбор и зарегистрированную общую проверку по затратам двух возможных исходов и границам их вероятности. |

`evidence.check_costs` в YAML сопоставляет идентификаторам задач положительные целые
единицы стоимости. Для остальных задач используется единица. Планирование повторяется
после каждого раунда; условия вывода проверяются по фактически полученным значениям.
Режимы с весами добавляют к попытке `planner.cost`, `planner.states`, `planner.optimal`
и `planner.compatible`. `planner.optimal` относится к стоимости совместного плана
одного раунда. При достижении лимита поиска используется лучшее найденное допустимое
решение либо независимый план. Разделяющая проверка указывается в `planner.probe`.
В этом случае `recovery.tasks` в предпросмотре показывает первый раунд, а следующие
раунды определяются результатом проверки.

Для `risk-aware` задайте `evidence.risk_probes`. Ключ — идентификатор источника
из `recovery`, значение содержит `pass_value`, `fail_value` и границы
`low_bps`, `high_bps` от 0 до 10 000. Проверка выбирается, если прогнозная
цена проверки и следующего независимого раунда ниже исходного независимого
плана на обоих концах интервала. `planner.risk` содержит решение, цену проверки,
остаточные цены и `worst_cost_scaled` в единицах стоимости, умноженных на 10 000.
После первого раунда используется взвешенный независимый план и фактический снимок.
