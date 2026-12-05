import numpy as np
import pandas as pd
from . import SEMILLAS
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    confusion_matrix,
    mean_absolute_error
)

def errorAngular(pred, real):

    pred = np.deg2rad(pred)

    diferencia = pred - real

    error = np.abs(np.arctan2(
        np.sin(diferencia),
        np.cos(diferencia)
    ))

    return np.rad2deg(error).mean()

def metricasTipo(pred, real):

    exactitud = accuracy_score(real, pred)

    balanceada = balanced_accuracy_score(real, pred)

    sensibilidad = recall_score(
        real, pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    matriz = confusion_matrix(
        real, pred,
        labels=[0, 1, 2]
    )

    return exactitud, balanceada, sensibilidad, matriz


def metricasIntensidad(pred, real):

    exactitud = accuracy_score(real, pred)

    mae = mean_absolute_error(real, pred)

    error_grave = np.mean(
        np.abs(pred - real) >= 2
    )

    matriz = confusion_matrix(
        real, pred,
        labels=[0, 1, 2, 3]
    )

    return exactitud, mae, error_grave, matriz



def evaluarModelo(modelo, X, azimut, tipo, intensidad):

    pred_az, pred_tipo, pred_int = modelo.predict(X)

    pred_az = pred_az.cpu().numpy()
    pred_tipo = pred_tipo.cpu().numpy()
    pred_int = pred_int.cpu().numpy()

    azimut = azimut.cpu().numpy()
    tipo = tipo.cpu().numpy()
    intensidad = intensidad.cpu().numpy()

    intensidad = intensidad.sum(axis=1)

    tronaduras = tipo == 1

    return {
        "azimut": errorAngular(pred_az, azimut),
        "tipo": metricasTipo(pred_tipo, tipo),
        "intensidad": metricasIntensidad(pred_int, intensidad),
        "azimutTronaduras": errorAngular(
            pred_az[tronaduras],
            azimut[tronaduras]
        )
    }

def evaluarSemillas(modelos, X, azimut, tipo, intensidad):

    resultados = []

    for modelo in modelos:

        resultado = evaluarModelo(
            modelo, X, azimut, tipo, intensidad
        )

        resultados.append(resultado)

    promedio = {
        "azimut": np.mean([
            r["azimut"] for r in resultados
        ]),

        "tipo": [
            np.mean([r["tipo"][i] for r in resultados], axis=0)
            for i in range(4)
        ],

        "intensidad": [
            np.mean([r["intensidad"][i] for r in resultados], axis=0)
            for i in range(4)
        ],
        "azimutTronaduras": np.mean([
            r["azimutTronaduras"] for r in resultados
        ])
    }

    return promedio

def variacionSemillas(modelos, histEnt, histVal, tVal):

    filas = []

    for i, modelo in enumerate(modelos):

        r = evaluarModelo(modelo, *tVal)

        exactitud, balanceada, sensClase, matriz = r["tipo"]
        exactitudInt, mae, errorGrave, matrizInt = r["intensidad"]

        filas.append({
            "Pérdida entrenamiento": histEnt[i]["total"][-1],
            "Pérdida validación": histVal[i]["total"][-1],
            "Error angular": r["azimut"],
            "Error angular tronaduras": r["azimutTronaduras"],
            "Exactitud tipo": exactitud,
            "Exactitud balanceada": balanceada,
            "Sensibilidad tectónico": sensClase[0],
            "Sensibilidad tronadura": sensClase[1],
            "Sensibilidad volcánico": sensClase[2],
            "Exactitud intensidad": exactitudInt,
            "MAE intensidad": mae,
            "Errores graves": errorGrave
        })

    return pd.DataFrame(filas, index=SEMILLAS)
