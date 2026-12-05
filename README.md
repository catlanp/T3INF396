# Tarea 3 — Redes neuronales para eventos sísmicos

## 1. Requisitos

- Python 3.12.4 (versión utilizada en el desarrollo).
- Visual Studio Code con las extensiones **Python** y **Jupyter**.
- Conexión a Internet para instalar dependencias y descargar el conjunto de datos.

## 2. Estructura del proyecto

Abrir la carpeta raíz del proyecto en Visual Studio Code. El notebook y los módulos deben quedar organizados de la siguiente manera:

```text
proyecto/
├── tarea3_catalan_luciano.ipynb
├── README.md
└── modulos/
    ├── __init__.py
    ├── preprocesamiento.py
    ├── etiquetas.py
    ├── nn.py
    ├── tensores.py
    ├── evaluacion.py
    ├── graficas.py
    ├── entrenamiento.py
    └── loss.py
```

Mantener los nombres indicados, sin sufijos numéricos de descarga. El archivo `__init__.py` contiene las semillas, el tamaño de lote y la tasa de aprendizaje utilizados por los módulos.

## 3. Crear el entorno virtual

En una terminal PowerShell, desde la carpeta raíz del proyecto, ejecutar:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib scikit-learn torch ipykernel
```

Los comandos utilizan directamente el intérprete del entorno virtual, por lo que no es necesario activarlo.

Las dependencias del código son NumPy, pandas, Matplotlib, scikit-learn y PyTorch. `ipykernel` permite ejecutar el notebook con el entorno creado. No se requiere una GPU ni instalar CUDA para ejecutar el código entregado.

## 4. Configurar el kernel

Registrar el entorno virtual como kernel de Jupyter:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name tarea3 --display-name "Python 3.12 (Tarea 3)"
```

1. Abrir `main_etiquetado.ipynb` en Visual Studio Code.
2. Presionar **Select Kernel**, en la esquina superior derecha del notebook.
3. Seleccionar **Python 3.12 (Tarea 3)** o el intérprete `.venv\Scripts\python.exe` desde **Python Environments**.
4. Reiniciar el kernel si existe una sesión previa.
5. Presionar **Run All** para ejecutar todas las celdas en orden.
