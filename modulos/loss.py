import torch
import torch.nn.functional as F


def azimutloss(pred, real):
    s,c = pred[:, 0] , pred[:, 1]
    loss = 1 - (s * torch.sin(real) + c * torch.cos(real))
    return loss.mean()


def typeloss(pred, real):

    return F.cross_entropy(pred, real)

def IlossNominal(pred, real):

    real = real.sum(dim=1).long()

    return F.cross_entropy(pred, real)

def Iloss(pred, real):

    loss = F.binary_cross_entropy_with_logits(
        pred, real, reduction="none"
    )

    return loss.sum(dim=1).mean()

def typelossPonderada(pred, real, pesos):
    return F.cross_entropy(pred,real, weight=pesos)

def lossPonderada(pred, real, pesos):

    azimut_pred, tipo_pred, intensidad_pred = pred
    azimut_real, tipo_real, intensidad_real = real

    loss_az = azimutloss(azimut_pred, azimut_real)
    loss_tipo = typelossPonderada(tipo_pred, tipo_real, pesos)
    loss_int = Iloss(intensidad_pred, intensidad_real)

    total = loss_az + loss_tipo + loss_int

    return total, loss_az, loss_tipo, loss_int

def lossNominal(pred, real):

    azimut_pred, tipo_pred, intensidad_pred = pred
    azimut_real, tipo_real, intensidad_real = real

    loss_az = azimutloss(azimut_pred, azimut_real)
    loss_tipo = typeloss(tipo_pred, tipo_real)
    loss_int = IlossNominal(intensidad_pred, intensidad_real)

    total = loss_az + loss_tipo + loss_int

    return total, loss_az, loss_tipo, loss_int


def azimutlossMSE(pred, real):

    real = real / (2 * torch.pi)

    return F.mse_loss(pred.squeeze(-1), real)

def lossMSE(pred, real):

    azimut_pred, tipo_pred, intensidad_pred = pred
    azimut_real, tipo_real, intensidad_real = real

    loss_az = azimutlossMSE(azimut_pred, azimut_real)
    loss_tipo = typeloss(tipo_pred, tipo_real)
    loss_int = Iloss(intensidad_pred, intensidad_real)

    total = loss_az + loss_tipo + loss_int

    return total, loss_az, loss_tipo, loss_int

def loss(pred, real):

    azimut_pred, tipo_pred, intensidad_pred = pred
    azimut_real, tipo_real, intensidad_real = real

    loss_az = azimutloss(azimut_pred, azimut_real)
    loss_tipo = typeloss(tipo_pred, tipo_real)
    loss_int = Iloss(intensidad_pred, intensidad_real)
    total = loss_az + loss_tipo + loss_int
    
    return total, loss_az, loss_tipo, loss_int