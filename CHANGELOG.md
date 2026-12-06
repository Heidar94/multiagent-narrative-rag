# Changelog

Todos los cambios relevantes del proyecto se documentan en este archivo.

El formato sigue [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y el versionado
sigue [SemVer](https://semver.org/lang/es/) en su rama `0.x` (el proyecto aún está en desarrollo: la interfaz de
línea de comandos y los formatos de `results/` pueden cambiar entre versiones menores).

## [0.7.0] - 2026-12-06

### Cambiado
- Few-shot activado: los 3 fragmentos de `prompts/fewshot_candidatos/` (acción con gag, flashback
  emocional con viñetas sin texto, hilo paralelo de la Marina) pasan a `prompts/fewshot/` y se añaden al prompt del Guionista
  de S0, S1 y S2 por igual. Las ejecuciones anteriores (`prueba1`–`prueba25`) se hicieron sin ellos, así que no son
  comparables con las nuevas.
- Juez por defecto (`llm.judge` en `config.yaml`): de `gemma` (Gemma 12B, que satura) a `qwen`, elegido tras la calibración
  humana de 12 textos (κ A/C/SE 0,39 frente a 0,29 de Gemma26; precisión de contradicciones 0,62 frente a 0,50). Ambos jueces
  detectan pocas de las contradicciones que marca el humano (recall 0,16 y 0,10).

### Añadido
- El informe de cada ejecución de S2 guarda el dossier (`report["dossier"]`) y su texto tal como lo recibieron los agentes
  (`report["dossier_text"]`), para poder mostrar un dossier real en la memoria.

- `stats --por-config`: una columna por (sistema, configuración) para separar S2 Qwen de S2 mixto (Exp. 2).

### Corregido
- `stats` sin `--por-config` promedia las configuraciones de un mismo sistema: con `prueba28` y `prueba29` juntas el «S2»
  mezclaba S2 Qwen y S2 mixto. El Exp. 1 se calcula con `prueba28` sola y el Exp. 2 con `--por-config`.
- `agreement` fallaba al imprimir el informe en la consola de Windows (cp1252 no tiene κ) aunque el archivo se generaba.

## [0.6.0] - 2026-12-05

### Añadido
- Menú principal (`python main.py` o `python main.py menu`) con todas las tareas del proyecto, sin recordar los comandos:
  generar historias, evaluar con un juez, estadística y tablas, exportar a Markdown, calibración humana del juez (crear
  textos ciegos y calcular el kappa), y, en «Datos y grafo», el EDA, crear o actualizar el grafo de conocimiento,
  extraer el corpus, el índice vectorial y la validación de escenarios; en «LM Studio y modelos», listar modelos y el piloto.
  Muestra el estado (corpus, grafo, índice, LM Studio, nº de ejecuciones), comprueba lo que cada acción necesita y cómo
  crearlo (p. ej. el EDA ofrece extraer antes el corpus), pide confirmación en las costosas o destructivas y, si una
  acción falla, muestra el error y vuelve al menú. Cada acción llama al mismo `cmd_*` que la línea de comandos.
  `python main.py generate -i` sigue abriendo solo el menú de generación. En las listas se admiten rangos (`2-4`).
- `build-kg --no-voice-cards` y `--no-chunks`: reconstruyen el grafo y los resúmenes conservando `voice_cards.json`
  (borrador que se revisa a mano) y los chunks. Los archivos que se sobrescriben (`kg.pkl`, `voice_cards.json`) dejan una copia `.bak`.
- `agreement` ya no exige `--runs`: toma las ejecuciones de `blind_key.csv`.

### Corregido
- `export --blind` se niega a sobrescribir una carpeta de calibración que ya tiene anotaciones rellenadas (`--force` para
  hacerlo igualmente).

## [0.5.0] - 2026-12-04

### Añadido
- Exportación a Markdown legible: `generate` guarda cada historia en `results/<run>/md/<escenario>__<sistema>__<config>.md`
  (cabecera con escenario, premisa, coste y estado del Revisor + el guion). `python main.py export --run <run>`
  (o `--gen archivo.jsonl`) hace lo mismo con ejecuciones ya generadas.
- Longitud del capítulo configurable: `generation.beats_min` / `generation.beats_max` fijan cuántos beats se le piden al
  Planificador (por defecto 3–5, como antes); con `beats_max` > 5 el prompt habla de «capítulo largo».
  Junto con `generation.min_words` / `max_words` y `max_tokens` del perfil permite probar capítulos más largos.

- Hechos del canon añadidos al dossier por código (`src/agents/facts.py`, sin LLM):
  - Muertes: para cada personaje fallecido en el corte, el resumen oficial de su capítulo de muerte y del siguiente
    (quién, dónde y cómo) en «HECHOS INMUTABLES», para que el Guionista y el Revisor no inventen la escena.
    Se recalcula cuando el Verificador del plan añade personajes.
  - Relaciones: el grafo guarda las apariciones conjuntas «en presente» de cada par de personajes
    (`graph["co_appearance"]`, `KnowledgeGraph.co_appearance(a, b, N)`). El dossier muestra los pares con primer y último
    capítulo juntos (se omiten los de más de `agents.relations_max_count`=100 capítulos, que son compañeros de tripulación;
    máximo `agents.max_relations`=6). Es una aproximación a «se conocen». Requiere reconstruir el grafo (`build-kg`).
- Los hechos del dossier no llevan el título del capítulo (el modelo lo copiaba como texto de una viñeta: «PORTGAS D. ACE DIES»).
- `agents.kg_facts` (por defecto `true`): `false` desactiva los hechos de muerte y relaciones para medir su efecto (ablación).
- `KnowledgeGraph.lookup` devuelve también `death_source` (`override` | `heuristic`).
- `prompts/fewshot_candidatos/`: 3 fragmentos de ejemplo (acción con gag, flashback emocional, hilo paralelo) adaptados de
  los capítulos de prueba de Jorge y neutralizados; no se cargan hasta moverlos a `prompts/fewshot/`.

- Calibración humana del juez (`src/eval/blind.py`, `agreement.py`, `report.py`):
  - `export --blind --run r1 r2 … --out NOMBRE [--seed N] [--scenarios …] [--systems …]` crea en `results/NOMBRE/` los textos
    anonimizados `blind/T01.md`… (solo corte y premisa; sin sistema, configuración, coste ni estado del Revisor; orden
    aleatorio con semilla), `blind_key.csv` (T01 → escenario, sistema, configuración, ejecución), `LEEME.md` y una plantilla
    `annotation/T01.csv` por texto: una fila por afirmación extraída por los jueces (SIN su veredicto), 3 filas `omitida` y
    los 14 ítems binarios; columnas `humano` (A/C/SE, 0/1) y `gravedad` (alta/baja).
  - `agreement --annotations results/NOMBRE/annotation --runs r1 r2 … [--judge J]` calcula por juez el kappa de Cohen humano
    frente a juez (veredictos A/C/SE, C frente al resto y 14 ítems), precisión y recall de las contradicciones (el recall
    cuenta las omitidas que añade el humano), qué marca el humano en las afirmaciones SIN_EVIDENCIA del juez y si el juez
    satura los ítems (≥ 95 % true). Escribe `agreement.md`, `agreement.json` y `disagreements.csv`.
  - El juez guarda `n_supported`, `n_unsupported` y `contradiction_rate_upper` = (contradichas + SIN_EVIDENCIA) / total
    (cota pesimista); las puntuaciones antiguas se completan desde sus `verdicts`.
  - `stats --run r1 r2 … [--judge J] [--out DIR]` (ahora admite varias ejecuciones) añade la cota pesimista a las métricas,
    comprueba si ordena los sistemas igual que la tasa principal (`ranking_cota_pesimista` en `stats.json`) y escribe la
    tabla por escenario y sistema con tiempo y estado del Revisor en `by_scenario.csv` y `by_scenario.md`.

### Corregido
- Si el Planificador no devuelve un JSON válido tras los reintentos (pasó con Qwen en `enies_01`: el capítulo salía vacío con
  «'beats' debe ser una lista de 3 a 5 elementos»), el pipeline sigue con un plan de un solo beat construido con la premisa y
  lo anota en el informe (`planificador_fallback`). Además se aceptan hasta 12 beats, en vez de rechazar los planes que
  se pasan del rango pedido.

### Cambiado
- El mensaje de error de `validate_plan` repite el rango de beats realmente pedido (antes decía siempre «de 3 a 5»).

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
