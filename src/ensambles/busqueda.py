"""Las 18 búsquedas por base: 3 representaciones x 3 ensambles x 2 estrategias.

Protocolo (diapositivas 11-16 y apéndices C-D):

1. Split 75/25 estratificado con semilla 42 (el mismo del LAB 02).
2. Tres folds estratificados dentro de TRAIN, calculados una sola vez y
   reutilizados por las 18 búsquedas (mismos índices, mismo orden).
3. Cada búsqueda recibe píxeles y un ``Pipeline(embedding, clasificador)`` sin
   ajustar, de modo que el embedding se aprende de nuevo en cada fold.
4. Se elige por macro-F1 medio de CV y se reajusta con todo TRAIN.
5. TEST se consulta solo cuando terminaron las 18 búsquedas.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE, TEST_SIZE
from src.datos.division import DivisorEstratificado
from src.ensambles.espacios import (
    ALGORITMOS,
    ESPACIOS,
    ESTRATEGIAS,
    N_FOLDS,
    N_ITER_RANDOM,
    REFIT,
    REPRESENTACIONES,
    SCORING,
    crear_ensambles,
    crear_representaciones,
    dimension_lda,
    tamano_espacio,
)
from src.ensambles.rutas import (
    dir_cv,
    dir_dataset,
    ruta_modelo_lab03,
    ruta_resumen,
)
from src.modelos import ConjuntoRostros, Particion


@dataclass
class BusquedaTerminada:
    representacion: str
    algoritmo: str
    estrategia: str
    buscador: object
    segundos: float


class ExperimentoEnsambles:
    """Ejecuta y registra las 18 búsquedas de una base de rostros."""

    def __init__(self, divisor: DivisorEstratificado | None = None,
                 verbose: bool = True) -> None:
        self.divisor = divisor or DivisorEstratificado()
        self.verbose = verbose

    # ------------------------------------------------------------------ API
    def ejecutar(self, conjunto: ConjuntoRostros) -> pd.DataFrame:
        destino = dir_dataset(conjunto.nombre)
        destino.mkdir(parents=True, exist_ok=True)
        dir_cv(conjunto.nombre).mkdir(parents=True, exist_ok=True)

        particion = self.divisor.dividir(conjunto)
        folds = self._folds(particion)
        self._guardar_split(conjunto, particion, folds)
        self._log(
            f"== LAB 03 · {conjunto.nombre} ==  C={conjunto.n_clases}  "
            f"train={particion.X_train.shape}  test={particion.X_test.shape}  "
            f"d_lda={dimension_lda(conjunto.n_clases)}"
        )

        terminadas = self._buscar(conjunto, particion, folds)
        # Recién aquí se mira TEST.
        resumen = self._evaluar(conjunto, particion, terminadas)
        self._guardar_resumen(resumen, conjunto.nombre)
        self._guardar_entorno(conjunto.nombre)
        return resumen

    # ------------------------------------------------------------- búsqueda
    @staticmethod
    def _folds(particion: Particion) -> list:
        divisor = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        return list(divisor.split(particion.X_train, particion.y_train))

    def _buscar(self, conjunto, particion, folds) -> list[BusquedaTerminada]:
        comun = dict(
            cv=folds,
            scoring=SCORING,
            refit=REFIT,
            n_jobs=1,
            return_train_score=True,
            error_score="raise",
        )
        representaciones = crear_representaciones(conjunto.n_clases)
        ensambles = crear_ensambles()
        terminadas: list[BusquedaTerminada] = []

        for rep in REPRESENTACIONES:
            for alg in ALGORITMOS:
                pipe = Pipeline(
                    [
                        ("embedding", clone(representaciones[rep])),
                        ("clasificador", clone(ensambles[alg])),
                    ]
                )
                for estrategia in ESTRATEGIAS:
                    if estrategia == "Grid":
                        buscador = GridSearchCV(clone(pipe), ESPACIOS[alg], **comun)
                    else:
                        buscador = RandomizedSearchCV(
                            clone(pipe),
                            ESPACIOS[alg],
                            n_iter=N_ITER_RANDOM,
                            random_state=RANDOM_STATE,
                            **comun,
                        )
                    inicio = perf_counter()
                    buscador.fit(particion.X_train, particion.y_train)
                    segundos = perf_counter() - inicio

                    nombre = f"{rep}_{alg}_{estrategia}"
                    pd.DataFrame(buscador.cv_results_).to_csv(
                        dir_cv(conjunto.nombre) / f"{nombre}_cv.csv", index=False
                    )
                    terminadas.append(
                        BusquedaTerminada(rep, alg, estrategia, buscador, segundos)
                    )
                    self._log(
                        f"  {rep:11} {alg:3} {estrategia:6} "
                        f"F1-CV={buscador.best_score_:.4f}  {segundos:7.1f}s  "
                        f"{buscador.best_params_}"
                    )
        return terminadas

    # ----------------------------------------------------------- evaluación
    def _evaluar(self, conjunto, particion, terminadas) -> pd.DataFrame:
        filas = []
        mejor_cv_grid: dict[tuple[str, str], float] = {}
        for t in terminadas:
            if t.estrategia == "Grid":
                mejor_cv_grid[(t.representacion, t.algoritmo)] = t.buscador.best_score_

        for t in terminadas:
            bus = t.buscador
            inicio = perf_counter()
            pred = bus.predict(particion.X_test)
            t_pred = perf_counter() - inicio

            nombre = f"{t.representacion}_{t.algoritmo}_{t.estrategia}"
            i = bus.best_index_
            n_cand = len(bus.cv_results_["params"])
            fila = dict(
                dataset=conjunto.nombre,
                n_clases=conjunto.n_clases,
                embedding=t.representacion,
                algoritmo=t.algoritmo,
                busqueda=t.estrategia,
                n_candidatos=n_cand,
                n_ajustes_cv=n_cand * N_FOLDS,
                mejores_parametros=json.dumps(
                    {k.replace("clasificador__", ""): v for k, v in bus.best_params_.items()}
                ),
                f1_cv=bus.best_score_,
                de_cv=bus.cv_results_["std_test_f1_macro"][i],
                accuracy_cv=bus.cv_results_["mean_test_accuracy"][i],
                f1_train_cv=bus.cv_results_["mean_train_f1_macro"][i],
                tiempo_busqueda_s=t.segundos,
                tiempo_refit_s=bus.refit_time_,
                tiempo_prediccion_s=t_pred,
                accuracy_test=accuracy_score(particion.y_test, pred),
                f1_test=f1_score(particion.y_test, pred, average="macro"),
            )
            fila["grid_mejor_cv_random"] = (
                bool(mejor_cv_grid[(t.representacion, t.algoritmo)] >= bus.best_score_ - 1e-12)
            )
            filas.append(fila)

            self._guardar_modelo(conjunto, particion, t, nombre)
            cm = confusion_matrix(particion.y_test, pred,
                                  labels=np.arange(conjunto.n_clases))
            pd.DataFrame(cm).to_csv(dir_dataset(conjunto.nombre) / "confusion"
                                    / f"{nombre}_confusion.csv", index=False)
            reporte = classification_report(
                particion.y_test, pred, labels=np.arange(conjunto.n_clases),
                target_names=conjunto.nombres_identidades[: conjunto.n_clases],
                output_dict=True, zero_division=0,
            )
            pd.DataFrame(reporte).T.to_csv(
                dir_dataset(conjunto.nombre) / "por_identidad" / f"{nombre}_por_identidad.csv"
            )
        resumen = pd.DataFrame(filas)
        if not resumen["grid_mejor_cv_random"].all():
            self._log("AVISO: algún Grid quedó bajo el mejor CV de Random.")
        return resumen

    # ---------------------------------------------------------- persistencia
    def _guardar_modelo(self, conjunto, particion, t, nombre) -> Path:
        ruta = ruta_modelo_lab03(conjunto.nombre, t.representacion, t.algoritmo, t.estrategia)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": t.buscador.best_estimator_,
                "dataset": conjunto.nombre,
                "embedding": t.representacion,
                "algoritmo": t.algoritmo,
                "busqueda": t.estrategia,
                "mejores_parametros": t.buscador.best_params_,
                "f1_cv": t.buscador.best_score_,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "indices_test": particion.indices_test,
                "nombres": conjunto.nombres_identidades,
                "alto": conjunto.alto,
                "ancho": conjunto.ancho,
            },
            ruta,
            compress=3,
        )
        return ruta

    def _guardar_split(self, conjunto, particion, folds) -> None:
        base = dir_dataset(conjunto.nombre)
        (base / "confusion").mkdir(parents=True, exist_ok=True)
        (base / "por_identidad").mkdir(parents=True, exist_ok=True)
        datos = {
            "dataset": conjunto.nombre,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "n_clases": conjunto.n_clases,
            "identidades": conjunto.nombres_identidades[: conjunto.n_clases],
            "indices_train": particion.indices_train.tolist(),
            "indices_test": particion.indices_test.tolist(),
            # Posiciones dentro de X_train (no índices globales).
            "folds": [
                {"entrenar": tr.tolist(), "validar": va.tolist()} for tr, va in folds
            ],
        }
        (base / "split_y_folds.json").write_text(json.dumps(datos), encoding="utf-8")

    @staticmethod
    def _guardar_resumen(resumen: pd.DataFrame, dataset: str) -> None:
        resumen.to_csv(dir_dataset(dataset) / "resumen_busquedas.csv", index=False)
        ruta = ruta_resumen()
        if ruta.exists():
            previo = pd.read_csv(ruta)
            previo = previo[previo["dataset"] != dataset]
            resumen = pd.concat([previo, resumen], ignore_index=True)
        resumen.to_csv(ruta, index=False)

    @staticmethod
    def _guardar_entorno(dataset: str) -> None:
        import os

        info = {
            "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sistema": platform.platform(),
            "procesador": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(),
            "n_jobs": 1,
        }
        (dir_dataset(dataset) / "entorno.json").write_text(
            json.dumps(info, indent=2), encoding="utf-8"
        )

    def _log(self, texto: str) -> None:
        if self.verbose:
            print(texto, flush=True)


def resumen_espacios() -> pd.DataFrame:
    """Tabla de presupuesto (diapositiva 40) calculada desde los espacios."""
    filas = []
    for alg in ALGORITMOS:
        n = tamano_espacio(alg)
        filas.append(dict(algoritmo=alg, grid_candidatos=n, grid_ajustes=n * N_FOLDS,
                          random_candidatos=N_ITER_RANDOM,
                          random_ajustes=N_ITER_RANDOM * N_FOLDS))
    return pd.DataFrame(filas)
