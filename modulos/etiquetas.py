import numpy as np

def codificarEtiquetas(df):

    df = df.copy()

    df["azimut"] = np.deg2rad(df["azimut"])

    df["tipo"] = df["tipo"].map({
        "Tectónico": 0,
        "Tronadura": 1,
        "Volcánico": 2
    })

    df["intensidad"] = df["intensidad"].map({
        "No percibido": 0,
        "Débil": 1,
        "Moderado": 2,
        "Fuerte": 3
    })

    return df


def codificarOrdinal(y):

    y = np.asarray(y)

    return (y[:, None] > np.arange(3)).astype(np.float32)