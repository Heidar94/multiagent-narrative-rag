"""Carga de ``config.yaml`` y resolución de rutas."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    """Lee la configuración (por defecto ``<repo>/config.yaml``)."""
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_of(cfg: dict, key: str) -> Path:
    """Ruta absoluta de ``cfg['paths'][key]`` (relativa a la raíz del repo)."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def llm_profile(cfg: dict, name: str | None = None, role: str = "generator") -> dict:
    """Perfil de LLM resuelto: mezcla ``base_url``/``api_key``/``timeout`` con el perfil."""
    llm = cfg["llm"]
    name = name or llm[role]
    if name not in llm["profiles"]:
        raise KeyError(f"Perfil de LLM desconocido: {name!r} (disponibles: {list(llm['profiles'])})")
    prof = copy.deepcopy(llm["profiles"][name])
    prof.update({
        "name": name,
        "base_url": llm["base_url"],
        "api_key": llm.get("api_key", "lm-studio"),
        "timeout": llm.get("timeout", 900),
        "retries": llm.get("retries", 2),
    })
    return prof
