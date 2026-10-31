# Changelog

Todos los cambios relevantes del proyecto se documentan en este archivo.

El formato sigue [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y el versionado
sigue [SemVer](https://semver.org/lang/es/) en su rama `0.x` (el proyecto aún está en desarrollo: la interfaz de
línea de comandos y los formatos de `results/` pueden cambiar entre versiones menores).

## [0.4.0] - 2026-10-31

### Añadido
- Menú interactivo para generar: `python main.py` (o `python main.py generate -i`) pregunta qué sistemas ejecutar
  (S0, S1, S2, varios o todos), el modelo general, escenarios, base vectorial y nombre de la ejecución, y pide
  confirmación antes de lanzar.
- Modelo propio por agente de S2 (`--role-model guionista=gemma26`, repetible, o `agents.role_profiles` en
  `config.yaml`). Agentes: `archivista`, `planificador`, `guionista`, `revisor`.
- Perfiles de modelo `magnum` (Magnum v4 12B) y `stheno` (Llama-3.1 8B Stheno) en `config.yaml`.
- Tests del reparto de llamadas por agente, de la etiqueta de configuración y del menú (47 tests en total).

### Cambiado
- `generate --systems` ya no tiene valor por defecto fijado en el parser: sin la opción se ejecutan los tres
  sistemas, como antes.
- El coste de S2 (`metrics`) suma las llamadas, tokens y segundos de todos los modelos en juego.
- El nombre de la configuración refleja la mezcla de modelos, p. ej.
  `qwen+guionista-gemma26+revisor-gemma26-chroma`. S0 y S1 usan siempre el modelo general.

## [0.3.0] - 2026-10-30

### Añadido
- Pipeline multi-agente completo (S2) y líneas base S0 (LLM solo) y S1 (RAG simple), con evaluación por juez
  externo (`evaluate`) y estadística (`stats`: Friedman, Wilcoxon + Holm, kappa de Cohen).
- Validador de escenarios contra el grafo (`validate-scenarios`) y 10 escenarios en 6 arcos (`eval/scenarios.jsonl`).
- `index --copy-from chroma|memory`: copia vectores ya calculados a otro backend sin volver a embeber.
- Perfiles de modelo `gemma26` (Gemma 4 26B A4B) y `qwen27` (Qwen 3.8 27B).
- Cuaderno de análisis exploratorio de la wiki de One Piece.
- Embedding de BGE-M3 indexando en GPU y consultando en CPU (`retrieval.device` / `retrieval.query_device`).
- Versiones de dependencias fijadas en `requirements.txt` (Python 3.12, conda env `TFM`).

### Cambiado
- Bucle Revisor/Guionista: prompts en español con «hechos inmutables» (los muertos no se salvan), el Revisor devuelve
  también cómo corregir, solo bloquean las contradicciones de severidad alta y los ítems `formato_guion` y
  `espanol_correcto`, y se devuelve la mejor versión del guion (no la última).
- El Verificador del plan añade al dossier los personajes del plan que el Archivista no había consultado.
- `max_script_revisions` se mantiene en 2 (con 4 el Guionista de 9B oscila y no mejora).
- Premisa de `marineford_02` corregida para ser coherente con el capítulo 600.

### Corregido
- Ids de chunk duplicados al indexar en Chroma.
- `reset()` de Qdrant local no vaciaba la colección.
- Los modelos «razonadores» de LM Studio agotaban `max_tokens` sin devolver contenido: se apaga con
  `reasoning_effort: none`.
- El filtro de canon descartaba personajes canon con alguna categoría `Non-Canon` suelta (p. ej. Zoro y Robin).

### Eliminado
- Qdrant como backend en uso: en modo local sobre HDD tardaba más de 30 min en cargar el índice. Se mantiene el
  código (híbrido densa + BM25) para el diseño 2×2 aparcado.

## [0.2.0] - 2026-10-28

### Añadido
- Extracción v2 de la wiki (una pasada): artículos de canon con infobox, capítulo, arco, personajes del capítulo y
  enlaces; redirecciones como alias; metadatos y análisis exploratorio.
- Grafo de conocimiento con NetworkX construido sin LLM (estado vital por capítulo, afiliaciones, debut).
- Arquitectura multi-agente v2 (Archivista, Planificador, Verificador del plan por código, Guionista, Revisor) con
  orquestación en LangGraph y un ejecutor propio de respaldo.
- Cliente de LM Studio (API compatible con OpenAI) y primeros perfiles de modelo (Qwen 3.5 9B, Gemma 4 12B, Bonsai 27B).
- Primera batería de tests con pytest (sin LM Studio).

### Cambiado
- `cleaner.py` conserva las plantillas útiles (`Nihongo`, `W`, `Ruby`, `B`) y se interpreta la tabla de personajes de
  cada capítulo.

## [0.1.0] - 2026-10-03

### Añadido
- Extractor y limpiador del volcado XML de la wiki de One Piece (primer commit).
