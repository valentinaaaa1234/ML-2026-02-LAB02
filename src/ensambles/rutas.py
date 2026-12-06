"""Rutas de salida del LAB 03 (separadas de las del LAB 02)."""

from __future__ import annotations

from pathlib import Path

from src.config import DIR_FIGURAS, DIR_MODELOS, DIR_RESULTADOS

DIR_RESULTADOS_LAB03 = DIR_RESULTADOS / "lab03"
DIR_MODELOS_LAB03 = DIR_MODELOS / "lab03"
DIR_FIGURAS_LAB03 = DIR_FIGURAS / "lab03"


def dir_dataset(dataset: str) -> Path:
    return DIR_RESULTADOS_LAB03 / dataset


def dir_cv(dataset: str) -> Path:
    return dir_dataset(dataset) / "cv_results"


def ruta_resumen() -> Path:
    return DIR_RESULTADOS_LAB03 / "resumen_busquedas.csv"


def ruta_modelo_lab03(dataset: str, rep: str, alg: str, estrategia: str) -> Path:
    return DIR_MODELOS_LAB03 / f"{dataset}_{rep}_{alg}_{estrategia}.joblib"
