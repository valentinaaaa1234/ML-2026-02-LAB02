#!/usr/bin/env python3
"""Orquestador de experimentos (punto de entrada).

Uso (con el entorno conda activado):

    python main.py olivetti       # PCA y LDA sobre Olivetti; Fisherfaces avisa
    python main.py lfw            # TODO(alumno): mismo protocolo cuando exista el cargador
    python main.py experimentos   # Olivetti e intento de LFW

LAB 03 (ensambles y búsqueda de hiperparámetros):

    python main.py ensambles                  # 18 búsquedas en Olivetti + 18 en LFW
    python main.py ensambles --dataset olivetti
    python main.py ensambles --dataset lfw
    python main.py figuras_ensambles          # rehace las figuras desde el CSV
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite `python main.py` sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import PipelineExperimentos  # noqa: E402


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Embeddings faciales (LAB 02) y ensambles con búsqueda (LAB 03).",
    )
    parser.add_argument(
        "etapa",
        choices=["olivetti", "lfw", "experimentos", "ensambles", "figuras_ensambles"],
        help=(
            "LAB 02: olivetti | lfw | experimentos. "
            "LAB 03: ensambles (36 búsquedas) | figuras_ensambles."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=["olivetti", "lfw", "ambos"],
        default="ambos",
        help="Solo para 'ensambles': base a procesar (por defecto, ambas).",
    )
    return parser


def ejecutar_ensambles(dataset: str) -> None:
    """LAB 03: 18 búsquedas por base y figuras de resumen."""
    import pandas as pd

    from src.config import asegurar_directorios
    from src.datos.lfw import CargadorLFW
    from src.datos.olivetti import CargadorOlivetti
    from src.ensambles import ExperimentoEnsambles
    from src.ensambles.rutas import ruta_resumen

    asegurar_directorios()
    cargadores = {"olivetti": CargadorOlivetti, "lfw": CargadorLFW}
    elegidos = list(cargadores) if dataset == "ambos" else [dataset]
    experimento = ExperimentoEnsambles()
    for nombre in elegidos:
        resumen = experimento.ejecutar(cargadores[nombre]().cargar())
        columnas = ["embedding", "algoritmo", "busqueda", "f1_cv", "de_cv",
                    "f1_test", "accuracy_test", "tiempo_busqueda_s"]
        print(resumen[columnas].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    figuras_ensambles(pd.read_csv(ruta_resumen()))


def figuras_ensambles(resumen=None) -> None:
    import pandas as pd

    from src.ensambles import FigurasEnsambles
    from src.ensambles.rutas import ruta_resumen

    if resumen is None:
        resumen = pd.read_csv(ruta_resumen())
    for ruta in FigurasEnsambles().todas(resumen):
        print(f"  figura {ruta}")


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    if args.etapa == "ensambles":
        ejecutar_ensambles(args.dataset)
        return 0
    if args.etapa == "figuras_ensambles":
        figuras_ensambles()
        return 0
    pipeline = PipelineExperimentos()
    acciones = {
        "olivetti": pipeline.ejecutar_olivetti,
        "lfw": pipeline.ejecutar_lfw,
        "experimentos": pipeline.ejecutar_experimentos,
    }
    acciones[args.etapa]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
