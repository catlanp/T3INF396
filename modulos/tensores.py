import torch
from torch.utils.data import TensorDataset, DataLoader
from . import TAM_LOTE


def crearTensores(X, azimut, tipo, intensidad):

    X = torch.tensor(X, dtype=torch.float32)
    azimut = torch.tensor(azimut, dtype=torch.float32)
    tipo = torch.tensor(tipo, dtype=torch.long)
    intensidad = torch.tensor(intensidad, dtype=torch.float32)

    return X, azimut, tipo, intensidad


def crearLoader(X, azimut, tipo, intensidad,
                batch_size=TAM_LOTE, shuffle=True):

    dataset = TensorDataset(X, azimut, tipo, intensidad)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return loader