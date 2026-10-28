"""Estadística de la comparación (diseño pareado, Demšar 2006).

Friedman sobre los sistemas, Wilcoxon por pares con corrección de Holm, tamaño del efecto r
(rango biserial → ``|Z|/sqrt(n)``) y kappa de Cohen para el acuerdo juez–humano / juez–juez.
"""
from __future__ import annotations

import itertools
import math

import pandas as pd
from scipy import stats


def holm_correction(pvalues: list[float]) -> list[float]:
    """Valores p ajustados por el método de Holm-Bonferroni (mismo orden que la entrada)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def pivot_scores(df: pd.DataFrame, metric: str, system_col: str = "system", scenario_col: str = "scenario_id") -> pd.DataFrame:
    """Tabla escenarios × sistemas (solo escenarios con valor en todos los sistemas)."""
    wide = df.pivot_table(index=scenario_col, columns=system_col, values=metric, aggfunc="mean")
    return wide.dropna()


def friedman_test(wide: pd.DataFrame) -> dict:
    if wide.shape[1] < 3:
        return {"statistic": None, "p": None, "n": len(wide), "note": "Friedman requiere ≥ 3 sistemas"}
    stat, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    k, n = wide.shape[1], len(wide)
    return {"statistic": float(stat), "p": float(p), "n": n, "kendall_w": float(stat / (n * (k - 1)))}


def effect_size_r(x: pd.Series, y: pd.Series) -> float:
    """r = Z / sqrt(n) a partir de Wilcoxon pareado (0 si todas las diferencias son nulas)."""
    d = (x - y).to_numpy()
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0
    ranks = stats.rankdata(abs(d))
    w_plus = float(ranks[d > 0].sum())
    mean = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    return abs((w_plus - mean) / sd) / math.sqrt(n) if sd else 0.0


def pairwise_wilcoxon(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(wide.columns, 2):
        diffs = wide[a] - wide[b]
        if (diffs == 0).all():
            p, stat = 1.0, 0.0
        else:
            res = stats.wilcoxon(wide[a], wide[b], zero_method="wilcox")
            p, stat = float(res.pvalue), float(res.statistic)
        rows.append({"a": a, "b": b, "n": len(wide), "mean_a": wide[a].mean(), "mean_b": wide[b].mean(),
                     "statistic": stat, "p": p, "r": effect_size_r(wide[a], wide[b])})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm_correction(out["p"].tolist())
        out["significant_0.05"] = out["p_holm"] < 0.05
    return out


def cohen_kappa(a: list, b: list) -> float:
    """Kappa de Cohen para dos anotadores con etiquetas categóricas."""
    if len(a) != len(b) or not a:
        raise ValueError("Las dos series deben tener la misma longitud (> 0)")
    n = len(a)
    labels = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def analyze(df: pd.DataFrame, metrics: list[str]) -> dict:
    """Friedman + Wilcoxon/Holm para cada métrica. Devuelve un dict serializable."""
    report: dict = {}
    for m in metrics:
        if m not in df.columns:
            continue
        wide = pivot_scores(df, m)
        if wide.empty or wide.shape[1] < 2:
            continue
        report[m] = {
            "means": wide.mean().round(4).to_dict(),
            "friedman": friedman_test(wide),
            "pairwise": pairwise_wilcoxon(wide).round(4).to_dict(orient="records"),
        }
    return report
