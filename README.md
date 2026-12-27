# Централизованное управление ИИ-агентами

Исследовательский прототип к магистерской диссертации Захарова Константина Михайловича. Оркестратор выполняет граф зависимостей, координирует исполнителей, проверяет вердикты по исходным основаниям и повторно использует подтверждённые результаты при изменении входных данных.

[Репозиторий проекта](https://github.com/KekDevLol/MagisterDisser)

## Установка и проверка

Нужны Python 3.12 и uv. Из корня репозитория выполните:

```powershell
uv sync --locked --extra artifact-peer
uv run --locked --extra artifact-peer orchestrator demo
uv run --locked --extra artifact-peer --with langgraph==1.0.5 pytest -q
```

Для штатного демо не нужны GPU, Ollama и учётная запись внешнего сервиса. В ответе демо появятся `length = 5` и `uppercase = HELLO`. Полная фиксация Python-зависимостей находится в `uv.lock`. В `requirements.txt` перечислено окружение базового запуска с поддержкой ArtifactPeer. Rust-зависимости зафиксированы в `rust/artifact-peer/Cargo.lock`.

## Сценарии

| Сценарий | Команда |
|---|---|
| Исполнить собственный граф из YAML | `uv run --locked --extra artifact-peer orchestrator run benchmarks/demo.yaml` |
| Проверить совместимость типов входов и выходов | `uv run --locked --extra artifact-peer orchestrator run config/graph-ontology.example.yaml` |
| Открыть локальную веб-панель | `uv run --locked --extra artifact-peer orchestrator web` и открыть http://127.0.0.1:8765 |
| Повторить серию по цене общей проверки без языковых моделей | `uv run --locked --extra artifact-peer python benchmarks/risk_evidence_probe.py --output thesis/out/reproduction/risk` |

### Демонстрация с 25 агентами

Установите Ollama, Rust с Cargo и Node.js. Затем скачайте модели и соберите локальный сервис артефактов:

```powershell
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
cargo build --locked --release --manifest-path rust/artifact-peer/Cargo.toml
uv run --locked --extra artifact-peer --with langgraph==1.0.5 python scripts/demo-audit25.py
```

Для запуска через **Run** в PyCharm установите `uv pip install --python .venv/Scripts/python.exe langgraph==1.0.5` и выберите этот интерпретатор проекта. Двадцать исполнителей проверяют записи отчётов, четыре объединяют выводы групп, координатор формирует вердикт с основаниями. Скрипт открывает HTML-трассу с вызовами Ollama, чтениями Rust ArtifactPeer и попаданиями TaskCache. Исходные данные сценария — агрегированные JSON в `benchmarks/`. В папке `thesis/out/defense/audit25-live` появляются результаты нового запуска.

## Архитектура

| Участок | Реализация |
|---|---|
| Координация | Python-пакет `src/orchestrator` проверяет DAG, запускает готовые узлы, ограничивает число параллельных модельных запросов. |
| Семантические контракты | `domain/ontology.py` и конфигурация графа задают иерархию типов и правила совместимости. |
| Проверка и объяснение вывода | `domain/evidence.py` описывает основания. Планировщик проверок в `orchestration/evidence*.py` возвращает вердикт и перечень подтверждающих оснований. |
| Транспорт | Rust ArtifactPeer обслуживает проекции полей по gRPC/Protobuf. Адаптеры моделей работают через HTTP. |
| Состояние | TaskCache сохраняет результаты узлов. Модели обслуживают собственный KV-кэш. SQLite-чекпойнты — экспериментальный механизм возобновления. Temporal используется для сравнения. |

[Контракты API](docs/api.md) · [Компоненты в Draw.io](figures/ch3-components-final.drawio) · [Потоки данных в Draw.io](figures/ch3-dfd.drawio)

## Воспроизводимость измерений

Стенд живого аудита: Windows 11, Python 3.12.10, Ryzen 7 7800X3D, NVIDIA GeForce RTX 5070, Ollama 0.40.16, локальный Rust ArtifactPeer. Межплатформенное сравнение использует LangGraph 1.0.5, n8n 1.123.0 и Temporal SDK 1.18.2, сервер 1.28.0. Seed основных серий аудита — 0–29, серии риска — 0–39, бутстрепа — 2026. Версии моделей и их дайджесты указаны в агрегатах живых запусков. Время на другой машине будет отличаться.

- [Протокол живого аудита](benchmarks/release-audit-25.md) и [сравнение движков](benchmarks/release-audit-25-platforms.md).
- [Полный и выборочный пересчёт](benchmarks/paired-revision-audit.md).
- [Совместное перепланирование](benchmarks/joint-evidence-replanning.md) и [выбор с учётом риска](benchmarks/risk-evidence-probe.md).
