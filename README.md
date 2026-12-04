# Sistema multi-agente + RAG para la continuidad narrativa (One Piece)

TFM del Máster en IA (UNIR). Dado un capítulo de corte **N** y una **premisa**, genera en español
una continuación en **formato guion de manga** sin contradecir el canon, y compara tres sistemas:

| Sistema | Qué hace |
|---|---|
| **S0** | LLM solo |
| **S1** | RAG simple (top-k, filtro `capítulo <= N`) |
| **S2** | Multi-agente: Archivista → Planificador → Verificador del plan (código) → Guionista → Revisor |

Principio de diseño: *LLM solo donde hace falta juicio; lo verificable, con código determinista sobre el grafo.*

## Puesta en marcha

```bash
pip install -r requirements.txt
python -m pytest tests -q            # no necesita LM Studio ni GPU
```

**Lo más cómodo es el menú principal**: `python main.py` (o `python main.py menu`) ofrece todas las tareas
—generar, evaluar, estadística, exportar a Markdown, calibración humana del juez, EDA, grafo de conocimiento, corpus,
índice vectorial y modelos de LM Studio—, comprueba lo que falta y pide confirmación en lo costoso o destructivo.

Pipeline (cada paso es también un subcomando de `main.py`):

```bash
python main.py ingest                # XML -> data/onepiece_clean.jsonl (+ redirects.json, CSV de metadatos)
python main.py eda                   # gráficas + informe en eda_results/
python main.py build-kg              # grafo NetworkX, resúmenes, fichas de voz y chunks (sin LLM)
python main.py build-kg --no-voice-cards --no-chunks   # solo grafo y resúmenes (conserva las fichas de voz editadas)
python main.py index --backend chroma    # embeddings BGE-M3 + índice (también: qdrant, memory)
python main.py models                # modelos que ve LM Studio -> copia los ids a config.yaml
python main.py pilot --profiles qwen gemma bonsai
python main.py generate --run r1 --systems S0 S1 S2 --profile qwen --backend chroma
python main.py generate -i          # solo el menú de generación: elegir S0 / S1 / S2 / todos, modelo, escenarios
python main.py generate --run r2 --systems S2 --profile qwen --role-model guionista=gemma26 --role-model revisor=gemma26
python main.py evaluate --gen results/r1/gen_qwen-chroma.jsonl --judge gemma
python main.py stats --run r1 r2     # Friedman/Wilcoxon, tabla por escenario (CSV y MD) y orden con la cota pesimista
python main.py export --run r1       # historias en Markdown legible (results/r1/md/)
# Calibración humana del juez (12 textos): textos anonimizados + plantillas de anotación, y kappa por juez
python main.py export --blind --run r1 r2 --out calibracion
python main.py agreement --annotations results/calibracion/annotation   # --runs es opcional (sale de blind_key.csv)
```

Antes de generar: arranca LM Studio con el servidor local (`http://localhost:1234/v1`) y ajusta los
`model` de `config.yaml` a los identificadores reales (`python main.py models`). La indexación con BGE-M3 y
LM Studio compiten por los 12 GB de VRAM: indexa con LM Studio parado (o usa `device: cpu`).

## Estructura

```
config.yaml              rutas, perfiles de LLM, recuperación, límites de revisión
kg_overrides.yaml        correcciones manuales del grafo (capítulo de muerte, debut)
prompts/                 prompts versionados (+ guía de estilo, formato de guion, fewshot/)
eval/scenarios.jsonl     escenarios {id, arco, capitulo_corte, personajes, premisa, trampas}
src/data/                extractor v2, cleaner, infobox, canon, chunker, voice_cards, summaries
src/kg/                  build_graph (sin LLM) y queries (alias, estado en N, comprobaciones)
src/retrieval/           embedder (BGE-M3 / hash), index (memory | chroma | qdrant híbrido), search
src/llm/                 cliente LM Studio, LLM falso para tests, prueba piloto
src/agents/              state, archivista, planificador(+verificador), guionista, revisor, graph (LangGraph)
src/baselines/           llm_only (S0), rag_only (S1)
src/eval/                kg_checks (violaciones temporales), judge (claims + checklists), stats
tests/                   pytest (datos, grafo, recuperación, cliente, agentes, juez, estadística)
```

## Cosas que debes saber (límites y decisiones)

* **Infoboxes**: los de los personajes principales viven en `Template:<Nombre> Tabs Top`, no en su página;
  el extractor los fusiona. Los capítulos aportan la tabla de personajes con anotaciones (`flashback`, `cover`...).
* **Capítulo de muerte** (`death_chapter`): el infobox solo da el estado *actual*. Se estima como el final de la
  primera racha de apariciones "en presente"; es una heurística. Fija a mano los personajes de tus escenarios en
  `kg_overrides.yaml` (ya están Ace y Barbablanca). Semántica: muerto al terminar N si `N >= death_chapter`.
* **Spoilers**: las fichas de personaje solo se indexan en secciones estables (Apariencia, Personalidad) y con el
  capítulo de debut como metadato. Los resúmenes de capítulo y el grafo sí son temporalmente fiables.
* **Canon**: una página es no-canon si es un episodio, tiene categoría *Merchandise* o la mayoría de sus categorías
  son `Non-Canon ...` (un personaje canon puede llevar alguna suelta).
* **Pendiente de ti**: `prompts/guia_estilo.md` (respaldar cada regla con fuente), `prompts/fewshot/` (2–3 escenas
  tuyas), `eval/scenarios.jsonl` (hay 7 borradores marcados `draft`; faltan hasta 30 y validar capítulos de corte),
  revisión manual de las fichas de voz de los personajes de los escenarios.
