"""Figuras del LAB 03: calidad, costo, confusión y errores por identidad."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.ensambles.espacios import ALGORITMOS, NOMBRES_ALGORITMOS, REPRESENTACIONES
from src.ensambles.rutas import DIR_FIGURAS_LAB03, dir_dataset

COLOR_GRID = "#257de0"
COLOR_RANDOM = "#f47230"
TINTA = "#1f1f1f"
TINTA_SUAVE = "#5c5c5c"
GRILLA = "#e7e7e7"
EJE = "#c2c2c2"
AZULES = LinearSegmentedColormap.from_list(
    "azules", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": EJE,
        "axes.labelcolor": TINTA,
        "xtick.color": TINTA_SUAVE,
        "ytick.color": TINTA_SUAVE,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


class FigurasEnsambles:
    """Genera las figuras a partir de resumen_busquedas.csv."""

    def __init__(self, directorio: Path = DIR_FIGURAS_LAB03) -> None:
        self.directorio = directorio
        self.directorio.mkdir(parents=True, exist_ok=True)

    def todas(self, resumen: pd.DataFrame) -> list[Path]:
        rutas = []
        for dataset, df in resumen.groupby("dataset"):
            rutas.append(self.barras(df, dataset, "f1_cv", "Macro-F1 (CV, media de 3 folds)"))
            rutas.append(self.barras(df, dataset, "f1_test", "Macro-F1 en TEST"))
            rutas.append(self.barras(df, dataset, "tiempo_busqueda_s",
                                     "Tiempo total de búsqueda (s)", decimales=0))
            rutas.append(self.calidad_vs_costo(df, dataset))
            mejor = self.mejor_configuracion(df)
            rutas.append(self.confusion(dataset, mejor))
            rutas.append(self.por_identidad(dataset, mejor))
        return rutas

    @staticmethod
    def mejor_configuracion(df: pd.DataFrame) -> pd.Series:
        """Se elige por CV (nunca por TEST)."""
        return df.sort_values(["f1_cv", "tiempo_busqueda_s"],
                              ascending=[False, True]).iloc[0]

    # ------------------------------------------------------------------
    def barras(self, df, dataset, columna, titulo, decimales=3) -> Path:
        fig, ejes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
        ancho = 0.38
        x = np.arange(len(ALGORITMOS))
        maximo = df[columna].max()
        for ax, rep in zip(ejes, REPRESENTACIONES):
            sub = df[df["embedding"] == rep].set_index(["algoritmo", "busqueda"])
            for desplaz, estrategia, color in ((-ancho / 2 - 0.01, "Grid", COLOR_GRID),
                                               (ancho / 2 + 0.01, "Random", COLOR_RANDOM)):
                valores = [sub.loc[(a, estrategia), columna] for a in ALGORITMOS]
                barras = ax.bar(x + desplaz, valores, ancho, color=color, label=estrategia,
                                linewidth=0)
                for b, v in zip(barras, valores):
                    ax.text(b.get_x() + b.get_width() / 2, v + maximo * 0.015,
                            f"{v:.{decimales}f}", ha="center", va="bottom",
                            fontsize=7, color=TINTA)
            ax.set_title(rep, color=TINTA)
            ax.set_xticks(x, [NOMBRES_ALGORITMOS[a] for a in ALGORITMOS], fontsize=8)
            ax.grid(True, axis="y", color=GRILLA, linewidth=0.8)
            ax.set_axisbelow(True)
        ejes[0].set_ylabel(titulo)
        ejes[0].set_ylim(0, maximo * 1.15)
        ejes[-1].legend(frameon=False, loc="upper right")
        fig.suptitle(f"{titulo} · {dataset}", color=TINTA)
        fig.tight_layout()
        return self._guardar(fig, f"{dataset}_{columna}.png")

    def calidad_vs_costo(self, df, dataset) -> Path:
        """Cada punto es una búsqueda: forma = ensamble, color = estrategia."""
        from matplotlib.lines import Line2D
        from matplotlib.ticker import FuncFormatter

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        marcadores = {"RF": "o", "ADA": "s", "GB": "^"}
        for estrategia, color in (("Grid", COLOR_GRID), ("Random", COLOR_RANDOM)):
            for alg, m in marcadores.items():
                sub = df[(df["busqueda"] == estrategia) & (df["algoritmo"] == alg)]
                ax.scatter(sub["tiempo_busqueda_s"], sub["f1_cv"], marker=m, s=54,
                           color=color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        lo, hi = df["tiempo_busqueda_s"].min(), df["tiempo_busqueda_s"].max()
        marcas = [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
                  if lo * 0.8 <= v <= hi * 1.25]
        ax.set_xticks(marcas)
        ax.set_xlabel("Tiempo de búsqueda (s, escala log)")
        ax.set_ylabel("Mejor macro-F1 de CV")
        ax.grid(True, color=GRILLA, linewidth=0.8)
        ax.set_axisbelow(True)
        leyenda = [Line2D([], [], marker="o", ls="", color=COLOR_GRID, label="Grid (12 candidatos)"),
                   Line2D([], [], marker="o", ls="", color=COLOR_RANDOM, label="Random (6 candidatos)")]
        leyenda += [Line2D([], [], marker=m, ls="", color=TINTA_SUAVE,
                           label=NOMBRES_ALGORITMOS[a]) for a, m in marcadores.items()]
        ax.legend(handles=leyenda, frameon=False, fontsize=7, loc="center left",
                  bbox_to_anchor=(1.0, 0.5))
        ax.set_title(f"Calidad frente a costo · {dataset}\n(un punto por búsqueda; 3 embeddings por forma y color)",
                     color=TINTA, fontsize=9)
        fig.tight_layout()
        return self._guardar(fig, f"{dataset}_calidad_vs_costo.png")

    def confusion(self, dataset, mejor) -> Path:
        nombre = f"{mejor['embedding']}_{mejor['algoritmo']}_{mejor['busqueda']}"
        cm = pd.read_csv(dir_dataset(dataset) / "confusion" / f"{nombre}_confusion.csv").values
        fig, ax = plt.subplots(figsize=(6, 5.2))
        from matplotlib.colors import PowerNorm

        # Escala de potencia: deja ver los errores aislados junto a la diagonal.
        im = ax.imshow(cm, cmap=AZULES, interpolation="nearest",
                       norm=PowerNorm(gamma=0.4, vmin=0, vmax=max(int(cm.max()), 1)))
        ax.set_xlabel("ID predicho")
        ax.set_ylabel("ID real")
        paso = 5 if cm.shape[0] > 20 else 2
        ax.set_xticks(range(0, cm.shape[0], paso))
        ax.set_yticks(range(0, cm.shape[0], paso))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fotografías de TEST (escala de potencia)")
        ax.set_title(
            f"{dataset} · {mejor['embedding']} + {NOMBRES_ALGORITMOS[mejor['algoritmo']]}"
            f" ({mejor['busqueda']})\nacc={mejor['accuracy_test']:.3f}  "
            f"macro-F1={mejor['f1_test']:.3f}",
            color=TINTA, fontsize=9,
        )
        fig.tight_layout()
        return self._guardar(fig, f"{dataset}_confusion_mejor.png")

    def por_identidad(self, dataset, mejor) -> Path:
        nombre = f"{mejor['embedding']}_{mejor['algoritmo']}_{mejor['busqueda']}"
        rep = pd.read_csv(dir_dataset(dataset) / "por_identidad"
                          / f"{nombre}_por_identidad.csv", index_col=0)
        rep = rep.drop(index=[i for i in rep.index
                              if i in ("accuracy", "macro avg", "weighted avg")])
        rep = rep.sort_values("f1-score")
        alto = max(4.0, 0.16 * len(rep))
        fig, ax = plt.subplots(figsize=(6.4, alto))
        y = np.arange(len(rep))
        ax.barh(y, rep["f1-score"], color=COLOR_GRID, height=0.7, linewidth=0)
        etiquetas = [f"{i} (n={int(s)})" for i, s in zip(rep.index, rep["support"])]
        ax.set_yticks(y, etiquetas, fontsize=6)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("F1 en TEST por identidad")
        ax.grid(True, axis="x", color=GRILLA, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"Errores por identidad · {dataset} · {nombre}", color=TINTA, fontsize=9)
        fig.tight_layout()
        return self._guardar(fig, f"{dataset}_f1_por_identidad.png")

    def _guardar(self, fig, nombre) -> Path:
        ruta = self.directorio / nombre
        fig.savefig(ruta, dpi=160)
        plt.close(fig)
        return ruta
