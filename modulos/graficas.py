import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd
from modulos.evaluacion import *

def graficarAzimut(df):
    fig, ax = plt.subplots(
        subplot_kw={'projection': 'polar'}
    )

    bins = np.histogram_bin_edges(
        np.deg2rad(df['azimut']),
        bins='fd',
        range=(0, 2*np.pi)
    )

    for tipo, grupo in df.groupby('tipo'):
        ax.hist(
            np.deg2rad(grupo['azimut']),
            bins=bins,
            label=tipo,
            alpha=0.5
        )

    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_title('Distribución de azimut por tipo de evento')

    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.1),
        ncol=3
    )

    plt.tight_layout()
    plt.show()


def graficarFrecuencias(df):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    tipo = df['tipo'].value_counts()
    intensidad = df['intensidad'].value_counts().sort_index()

    ax[0].bar(tipo.index, tipo.values)
    ax[0].set_title('Frecuencia por tipo de evento')
    ax[0].set_xlabel('Tipo')
    ax[0].set_ylabel('Frecuencia')

    ax[1].bar(intensidad.index.astype(str), intensidad.values)
    ax[1].set_title('Frecuencia por nivel de intensidad')
    ax[1].set_xlabel('Intensidad')
    ax[1].set_ylabel('Frecuencia')

    plt.tight_layout()
    plt.show()


def graficarPerdidas(histEnt, histVal, flag = False):

    

    salidas = ['azimut', 'tipo', 'intensidad']
    totalGraf = 3
    if flag:
        salidas.append("total")
        totalGraf = 4
    
    
    fig, ax = plt.subplots(1, totalGraf, figsize=(15, 4))
        

    for i, salida in enumerate(salidas):

        ent = np.mean([h[salida] for h in histEnt], axis=0)
        val = np.mean([h[salida] for h in histVal], axis=0)

        epocas = np.arange(1, len(ent) + 1)

        ax[i].plot(epocas, ent, label='Entrenamiento')
        ax[i].plot(epocas, val, label='Validación')

        ax[i].set_title(f'Pérdida de {salida}')
        ax[i].set_xlabel('Época')
        ax[i].set_ylabel('Pérdida')
        ax[i].legend()
        ax[i].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
def graficarMatrizConfusion(matriz):

    fig, ax = plt.subplots(figsize=(6, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=["Tectonico", "Tronadura", "Volcanico"]
    )

    disp.plot(
        cmap="Blues",
        ax=ax,
        values_format=".2f",
        colorbar=False
    )

    ax.set_title("Matriz de confusión")
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    plt.tight_layout()
    plt.show()

def ReporteModelo(resultados):

    exactitud, balanceada, sensClase, matriz = resultados["tipo"]
    exactitudInt, mae, errorGrave, matrizInt = resultados["intensidad"]

    datos = {
        "Error angular medio (°)": resultados["azimut"],
        "Error angular medio de Tronaduras" : resultados["azimutTronaduras"],
        "Exactitud tipo": exactitud,
        "Exactitud balanceada": balanceada,
        "Sensibilidad tectónico": sensClase[0],
        "Sensibilidad tronadura": sensClase[1],
        "Sensibilidad volcánico": sensClase[2],
        "Exactitud intensidad": exactitudInt,
        "MAE intensidad": mae,
        "Fracción de errores graves": errorGrave
    }

    df = pd.DataFrame.from_dict(
        datos, orient="index", columns=["Promedio"]
    )
    print(df)
    graficarMatrizConfusion(matriz)



def graficarDensidadAzimut(modelosBase, modelosMSE, X, azimut):

    real = np.rad2deg(azimut.cpu().numpy())

    fig, ax = plt.subplots(
        1, 2, figsize=(13, 6),
        sharex=True, sharey=True,
        constrained_layout=True
    )

    fig.suptitle("Azimut predicho contra el observado")

    redes = [modelosBase, modelosMSE]
    nombres = ["Red base", "Red MSE"]

    graficos = []

    for i, modelos in enumerate(redes):

        observados = []
        predichos = []

        for modelo in modelos:

            pred, _, _ = modelo.predict(X)

            observados.extend(real)
            predichos.extend(pred.cpu().numpy())

        hb = ax[i].hexbin(
            observados,
            predichos,
            gridsize=40,
            cmap="Blues",
            mincnt=1,
            bins="log",
            extent=(0, 360, 0, 360)
        )

        graficos.append(hb)

        ax[i].plot([0, 360], [0, 360], "r--")

        ax[i].set_title(nombres[i])
        ax[i].set_xlabel("Azimut observado (°)")
        ax[i].set_ylabel("Azimut predicho (°)")
        ax[i].set_xlim(0, 360)
        ax[i].set_ylim(0, 360)
        ax[i].set_aspect("equal")

    vmax = max(g.get_array().max() for g in graficos)

    for g in graficos:
        g.set_clim(1, vmax)

    fig.colorbar(
        graficos[0],
        ax=ax,
        label="Cantidad de predicciones"
    )

    plt.show()
def graficarMatricesIntensidad(resultadosBase, resultadosNominal):

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    matrices = [
        resultadosBase["intensidad"][3],
        resultadosNominal["intensidad"][3]
    ]

    nombres = ["Red base (Ordinal)", "Red nominal"]

    clases = ["No percibido", "Débil", "Moderado", "Fuerte"]

    vmax = max(matriz.max() for matriz in matrices)

    for i, matriz in enumerate(matrices):

        disp = ConfusionMatrixDisplay(
            confusion_matrix=matriz,
            display_labels=clases
        )

        disp.plot(
            ax=ax[i],
            cmap="Blues",
            values_format=".2f",
            colorbar=False,
            im_kw={"vmin": 0, "vmax": vmax},
            xticks_rotation=30
        )

        ax[i].set_title(nombres[i])
        ax[i].set_xlabel("Intensidad predicha")
        ax[i].set_ylabel("Intensidad observada")

    fig.suptitle("Matrices de confusión de intensidad")

    plt.tight_layout()
    plt.show()