import torch
import numpy as np

from .nn import RedNeuronal
from .loss import loss
from . import SEMILLAS, TASA_APRENDIZAJE

def entrenar(modelo, lEnt, lVal, epocas,
             funcionLoss=loss, adamW=False, weightDecay=0):

    if adamW:
        optimizador = torch.optim.AdamW(
            modelo.parameters(),
            lr=TASA_APRENDIZAJE,
            weight_decay=weightDecay
        )
    else:
        optimizador = torch.optim.Adam(
            modelo.parameters(),
            lr=TASA_APRENDIZAJE
        )
    
    claves = ['total', 'azimut', 'tipo', 'intensidad']

    historial_ent = {k: [] for k in claves}
    historial_val = {k: [] for k in claves}

    for epoca in range(epocas):
        modelo.train()
        perdida_train = {k: 0 for k in claves}
        for x, azimut, tipo, intensidad in lEnt:
            optimizador.zero_grad()
            pred = modelo(x)
            real = (azimut, tipo, intensidad)
            perdidas = funcionLoss(pred, real)
            perdidas[0].backward()
            optimizador.step()
            for k, p in zip(claves, perdidas):
                perdida_train[k] += p.item() * len(x)

        for k in claves:
            historial_ent[k].append(
                perdida_train[k] / len(lEnt.dataset)
            )

        modelo.eval()

        perdida_val = {k: 0 for k in claves}

        with torch.no_grad():

            for x, azimut, tipo, intensidad in lVal:

                pred = modelo(x)
                real = (azimut, tipo, intensidad)

                perdidas = funcionLoss(pred, real)

                for k, p in zip(claves, perdidas):
                    perdida_val[k] += p.item() * len(x)

        for k in claves:
            historial_val[k].append(
                perdida_val[k] / len(lVal.dataset)
            )

    return historial_ent, historial_val

def entrenarSemillas2(neuronas, lEnt, lVal, epocas,
                      claseRed=RedNeuronal, funcionLoss=loss,
                      adamW=False, weightDecay=0, dropOut=None):

    modelos = []
    historialesEnt = []
    historialesVal = []

    for i, seed in enumerate(SEMILLAS):

        epoca = epocas[i]

        torch.manual_seed(seed)
        np.random.seed(seed)

        if dropOut is not None:
            modelo = claseRed(neuronas, dropOut)
        else:
            modelo = claseRed(neuronas)

        hist_ent, hist_val = entrenar(
            modelo, lEnt, lVal, epoca,
            funcionLoss, adamW, weightDecay
        )

        modelos.append(modelo)
        historialesEnt.append(hist_ent)
        historialesVal.append(hist_val)

    return modelos, historialesEnt, historialesVal

def entrenarSemillas(neuronas, lEnt, lVal, epocas,
                     claseRed=RedNeuronal, funcionLoss=loss,
                     adamW=False, weightDecay=0, dropOut = None):

    modelos = []
    historialesEnt = []
    historialesVal = []

    for seed in SEMILLAS:

        torch.manual_seed(seed)
        np.random.seed(seed)

        if dropOut is not None:
            modelo = claseRed(neuronas, dropOut)
        else:
            modelo = claseRed(neuronas)

        hist_ent, hist_val = entrenar(
            modelo, lEnt, lVal, epocas,
            funcionLoss, adamW, weightDecay
        )

        modelos.append(modelo)
        historialesEnt.append(hist_ent)
        historialesVal.append(hist_val)

    return modelos, historialesEnt, historialesVal