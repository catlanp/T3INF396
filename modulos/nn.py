import torch
import torch.nn as nn
import torch.nn.functional as F


class RedNeuronal(nn.Module):
    
    def __init__(self, neuronas):
        super().__init__()
        capas = []
        entrada = 14
        for n in neuronas:
            capas.append(nn.Linear(entrada,n))
            capas.append(nn.ReLU())
            entrada = n
        self.red = nn.Sequential(*capas)

        self.azimut = nn.Linear(entrada,2)
        self.tipo = nn.Linear(entrada,3)
        self.intensidad = nn.Linear(entrada,3)

    def forward(self,x):
        h = self.red(x)
        azimut = F.normalize(self.azimut(h), p = 2, dim = 1)
        tipo = self.tipo(h)
        intensidad = self.intensidad(h)
        return azimut, tipo, intensidad

    def predict(self, x):
        self.eval()
        with torch.no_grad():

            azimut, tipo, intensidad = self(x)
            pred_azimut = torch.atan2(azimut[:, 0], azimut[:, 1])
            pred_azimut = torch.rad2deg(pred_azimut) % 360
            pred_tipo = torch.argmax(tipo, dim=1)
            pred_intensidad = (torch.sigmoid(intensidad) > 0.5).sum(dim=1)

        return pred_azimut, pred_tipo, pred_intensidad


class RedNeuronalMSE(nn.Module):
    def __init__(self, neuronas):
            super().__init__()
            capas = []
            entrada = 14
            
            for n in neuronas:
                capas.append(nn.Linear(entrada,n))
                capas.append(nn.ReLU())
                entrada = n
            
            self.red = nn.Sequential(*capas)
            self.azimut = nn.Linear(entrada,1)
            self.tipo = nn.Linear(entrada,3)
            self.intensidad = nn.Linear(entrada,3)
    
    def forward(self,x):

        h = self.red(x)
        azimut = self.azimut(h)
        tipo = self.tipo(h)
        intensidad = self.intensidad(h)
        return azimut, tipo, intensidad

    def predict(self, x):
        self.eval()
        with torch.no_grad():

            azimut, tipo, intensidad = self(x)
            pred_azimut = (azimut.squeeze(-1) * 360) % 360
            pred_tipo = torch.argmax(tipo, dim=1)
            pred_intensidad = (torch.sigmoid(intensidad) > 0.5).sum(dim=1)

        return pred_azimut, pred_tipo, pred_intensidad
    
class RedNeuronalNominal(nn.Module):

    def __init__(self, neuronas):
        super().__init__()

        capas = []
        entrada = 14

        for n in neuronas:
            capas.append(nn.Linear(entrada, n))
            capas.append(nn.ReLU())
            entrada = n

        self.red = nn.Sequential(*capas)

        self.azimut = nn.Linear(entrada, 2)
        self.tipo = nn.Linear(entrada, 3)
        self.intensidad = nn.Linear(entrada, 4)

    def forward(self, x):

        h = self.red(x)

        azimut = F.normalize(self.azimut(h), p=2, dim=1)
        tipo = self.tipo(h)
        intensidad = self.intensidad(h)

        return azimut, tipo, intensidad

    def predict(self, x):

        self.eval()

        with torch.no_grad():

            azimut, tipo, intensidad = self(x)

            pred_azimut = torch.atan2(azimut[:, 0], azimut[:, 1])
            pred_azimut = torch.rad2deg(pred_azimut) % 360

            pred_tipo = torch.argmax(tipo, dim=1)
            pred_intensidad = torch.argmax(intensidad, dim=1)

        return pred_azimut, pred_tipo, pred_intensidad
    
class RedNeuronalDropOut(nn.Module):
    
    def __init__(self, neuronas,dropOut):
        super().__init__()
        capas = []
        entrada = 14
        for n in neuronas:
            capas.append(nn.Linear(entrada,n))

            capas.append(nn.ReLU())
            capas.append(nn.Dropout(p = dropOut))
            entrada = n
        self.red = nn.Sequential(*capas)

        self.azimut = nn.Linear(entrada,2)
        self.tipo = nn.Linear(entrada,3)
        self.intensidad = nn.Linear(entrada,3)

    def forward(self,x):
        h = self.red(x)
        azimut = F.normalize(self.azimut(h), p = 2, dim = 1)
        tipo = self.tipo(h)
        intensidad = self.intensidad(h)
        return azimut, tipo, intensidad

    def predict(self, x):
        self.eval()
        with torch.no_grad():

            azimut, tipo, intensidad = self(x)
            pred_azimut = torch.atan2(azimut[:, 0], azimut[:, 1])
            pred_azimut = torch.rad2deg(pred_azimut) % 360
            pred_tipo = torch.argmax(tipo, dim=1)
            pred_intensidad = (torch.sigmoid(intensidad) > 0.5).sum(dim=1)

        return pred_azimut, pred_tipo, pred_intensidad
