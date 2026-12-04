"""Tablas de resultados: por escenario y sistema (con tiempo y estado del Revisor) y comprobación de que la cota
pesimista de contradicciones ordena los sistemas igual que la tasa principal."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def enrich(row: dict) -> dict:
    """Completa ``n_supported``/``n_unsupported``/``contradiction_rate_upper`` en puntuaciones antiguas (desde ``verdicts``)."""
    if "n_unsupported" not in row:
        verdicts = row.get("verdicts") or []
        unsup = sum(v.get("veredicto") == "SIN_EVIDENCIA" for v in verdicts)
        row["n_unsupported"] = unsup
        row["n_supported"] = sum(v.get("veredicto") == "APOYADA" for v in verdicts)
    n = row.get("n_claims") or 0
    if "contradiction_rate_upper" not in row:
        row["contradiction_rate_upper"] = round((row.get("n_contradicted", 0) + row["n_unsupported"]) / n, 4) if n else None
    return row


def load_scores(results_dir: Path, runs: list[str], judge: str | None = None) -> list[dict]:
    rows: list[dict] = []
    for run in runs:
        for f in sorted((Path(results_dir) / run).glob("scores_*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = enrich(json.loads(line))
                    r["run"] = run
                    if judge is None or r.get("judge") == judge:
                        rows.append(r)
    return rows


def load_gen_index(results_dir: Path, runs: list[str]) -> dict[tuple[str, str, str], dict]:
    """(escenario, sistema, configuración) -> datos de la generación (estado del Revisor, plan de respaldo, error)."""
    index: dict[tuple[str, str, str], dict] = {}
    for run in runs:
        for f in sorted((Path(results_dir) / run).glob("gen_*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                rep = r.get("report") or {}
                index[(r["scenario_id"], r["system"], r.get("config", ""))] = {
                    "approved": (rep.get("review") or {}).get("approved") if r["system"] == "S2" else None,
                    "script_revisions": rep.get("script_revisions"),
                    "plan_fallback": any(h.get("step") == "planificador_fallback" for h in rep.get("history", [])),
                    "error": rep.get("error"),
                }
    return index


def _revisor_text(system: str, info: dict | None) -> str:
    if system != "S2" or not info:
        return "-"
    txt = ("aprobado" if info["approved"] else "no aprobado") + f" ({info.get('script_revisions') or 0} reesc.)"
    return txt + (" [plan de respaldo]" if info.get("plan_fallback") else "")


def scenario_table(rows: list[dict], gen_index: dict) -> pd.DataFrame:
    out = []
    for r in rows:
        info = gen_index.get((r["scenario_id"], r["system"], r.get("config", "")))
        out.append({
            "escenario": r["scenario_id"], "sistema": r["system"], "configuracion": r.get("config", ""),
            "juez": r.get("judge", ""), "run": r.get("run", ""),
            "afirmaciones": r.get("n_claims"), "contradichas": r.get("n_contradicted"),
            "sin_evidencia": r.get("n_unsupported"), "tasa": r.get("contradiction_rate"),
            "tasa_cota": r.get("contradiction_rate_upper"),
            "violaciones_grafo": r.get("temporal_violations"), "avisos_grafo": r.get("temporal_warnings"),
            "consistencia": r.get("consistency_score"), "calidad": r.get("quality_score"), "estilo": r.get("style_score"),
            "palabras": r.get("words"), "revisor": _revisor_text(r["system"], info), "segundos": r.get("seconds"),
        })
    df = pd.DataFrame(out)
    return df.sort_values(["escenario", "sistema", "configuracion", "juez"]).reset_index(drop=True) if len(df) else df


def to_markdown(df: pd.DataFrame) -> str:
    """Tabla Markdown sin depender de ``tabulate``."""
    if df.empty:
        return "_(sin datos)_\n"
    cols = list(df.columns)
    fmt = lambda v: "" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def ranking_check(rows: list[dict]) -> dict:
    """¿La cota pesimista ordena los sistemas igual que la tasa principal? (menor tasa = mejor)."""
    df = pd.DataFrame([r for r in rows if r.get("contradiction_rate") is not None])
    if df.empty:
        return {"same_order": None, "note": "sin datos"}
    configs = df.groupby("system")["config"].nunique()
    df["etiqueta"] = [f"{s} · {c}" if configs[s] > 1 else s for s, c in zip(df["system"], df["config"])]
    primary = df.groupby("etiqueta")["contradiction_rate"].mean().sort_values(kind="stable")
    upper = df.groupby("etiqueta")["contradiction_rate_upper"].mean().sort_values(kind="stable")
    return {"primary_order": list(primary.index), "upper_order": list(upper.index),
            "same_order": list(primary.index) == list(upper.index),
            "primary_means": primary.round(4).to_dict(), "upper_means": upper.round(4).to_dict()}


def write_tables(df: pd.DataFrame, out_dir: Path, stem: str = "by_scenario") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out_dir / f"{stem}.csv", out_dir / f"{stem}.md"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    md_path.write_text(to_markdown(df), encoding="utf-8")
    return csv_path, md_path
