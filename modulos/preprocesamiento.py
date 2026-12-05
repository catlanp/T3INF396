import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
def cargarDatos():
    df = pd.read_csv("https://aavelozb.github.io/data/sismos_quebrada_honda.csv")
    return df
def transformarVariables(df):
    df2 = df.copy()

    df2["razon_sp"] = np.log(df2["razon_sp"])
    df2["duracion"] = np.log(df2["duracion"])

    df2["hora_cos"] = np.cos(2 * np.pi * df2["hora"]/24)
    df2["hora_sen"] = np.sin(2 * np.pi * df2["hora"]/24)

    df2 = df2.drop(columns = ["hora"])
    df2 = df2.drop(columns = ["id_evento"])
    return df2

def separarDatos(df):

    ent = df[df["conjunto"] == "entrenamiento"].copy()
    val = df[df["conjunto"] == "validacion"].copy()
    pru = df[df["conjunto"] == "prueba"].copy()

    return ent, val, pru

def separarXY(df):
    x = df.drop(columns = [
        "azimut",
        "tipo",
        "intensidad",
        "conjunto"
    ])
    y = df[["azimut", "tipo", "intensidad"]].copy()
    return x,y

def estandarizarDatos(ent, val):

    scaler = StandardScaler()

    X_ent = scaler.fit_transform(ent)
    X_val = scaler.transform(val)

    return X_ent, X_val,scaler