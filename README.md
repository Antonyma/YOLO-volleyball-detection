# 🏐 Detección de jugadores y balón en voleibol con YOLO

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF)
![License](https://img.shields.io/badge/license-MIT-green)

Detección en tiempo real de **jugadores** y **balón** en partidos de voleibol con modelos YOLO de Ultralytics. El proyecto compara **YOLOv8n (Nano)** y **YOLOv8s (Small)** sobre un dataset propio y conserva los pesos entrenados para reproducir los resultados.

| Etiquetado original (Roboflow) | Predicción del modelo |
| :---: | :---: |
| <img src="assets/labeled.jpg" width="400"> | <img src="assets/predicted.jpg" width="400"> |

## Resultados

Entrenamiento a 640×640 en Apple M2 (Ultralytics 8.3.40, Torch 2.5.1), diciembre de 2024:

| Modelo | Épocas | mAP@0.5 global | `Player` | `Ball` |
| :--- | :---: | :---: | :---: | :---: |
| YOLOv8n | 100 | 11,1 % | – | – |
| **YOLOv8s** | 50 | **91,0 %** | 98,9 % | 88,3 % |

> ⚠️ **Limitaciones del experimento.** Las dos variantes se entrenaron con un número distinto de épocas y el dataset es pequeño (439 imágenes), por lo que la diferencia tan grande entre ambos modelos no debe atribuirse solo a la arquitectura. Las métricas no se han recalculado con la versión actual del código. Una comparación justa requiere mismas épocas, mismas semillas y un conjunto de validación fijo (pendiente).

## Estructura

```
.
├── data/
│   └── data.yaml.example   # plantilla del dataset (el YAML real no está en el repo)
├── src/
│   ├── common.py           # dispositivo automático, colores y dibujo de cajas
│   ├── train.py            # entrenamiento
│   ├── predict_image.py    # inferencia en imágenes
│   └── predict_video.py    # inferencia en vídeos o webcam
├── models/                 # pesos YOLOv8n-100e.pt y YOLOv8s-50e.pt
├── assets/                 # imágenes del experimento original
└── requirements.txt
```

## Instalación

Requiere Python 3.10 o superior (probado con 3.12).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Para aceleración por GPU instala antes PyTorch con el build adecuado: <https://pytorch.org/get-started/locally/>. En Apple Silicon se usa `mps` automáticamente.

## Uso rápido

```bash
# Una imagen
python src/predict_image.py --source assets/labeled.jpg --output assets/predicted_new.jpg

# Un vídeo (salida por defecto: <entrada>_detected.mp4)
python src/predict_video.py --source "ruta/al/partido.mp4"

# Webcam con vídeo en vivo (salir con 'q')
python src/predict_video.py --source 0 --show
```

Por defecto se usan los pesos `models/YOLOv8s-50e.pt` y un umbral de confianza de `0.5` (`--conf`). Jugadores en azul, balón en verde. Para cambiar de modelo: `--model models/YOLOv8n-100e.pt`.

## Dataset

Creado a partir de vídeos de YouTube y etiquetado con Roboflow: [universe.roboflow.com/antonyma/volleyball-video](https://universe.roboflow.com/antonyma/volleyball-video/dataset/2) (439 imágenes tras el posprocesado; clases `Ball` y `Player`).

Las imágenes y el `data.yaml` original **no están incluidos** en el repositorio. Para entrenar:

```bash
cp data/data.yaml.example data/data.yaml     # PowerShell: Copy-Item
```

Después edita `data/data.yaml` con la ruta real de las imágenes y verifica el orden de las clases.

## Entrenamiento

```bash
# Configuración del experimento original (YOLOv8s, 50 épocas)
python src/train.py --data data/data.yaml --epochs 50

# Familia más reciente de Ultralytics (requiere reentrenar)
python src/train.py --data data/data.yaml --model yolo26s.pt --epochs 50
```

Opciones: `--model`, `--imgsz` (640 por defecto), `--device` (`auto`, `cpu`, `mps`, `cuda`, índice de GPU) y `--name`. Con `auto` se elige CUDA, luego MPS y por último CPU. Los resultados se guardan en `runs/detect/`.

## Conclusiones

- Los modelos ligeros son rápidos pero necesitan datasets más grandes y diversos para tareas de alta precisión, sobre todo con objetos pequeños como el balón.
- Para este caso de uso, YOLOv8s es la opción recomendada.
- Modelos más recientes (p. ej. YOLO26s) están disponibles, pero sus pesos COCO no están validados en este dataset.

## Próximos pasos

-  Ampliar el dataset, especialmente con ejemplos del balón.
-  Repetir la comparación con las mismas épocas y un split de validación fijo.
-  Exportar a ONNX / TensorRT y medir FPS con un protocolo documentado.

## Autor

Antonio Jesús Angulo Magdaleno · [LinkedIn](https://www.linkedin.com/in/antoniojesusangulomagdaleno)
