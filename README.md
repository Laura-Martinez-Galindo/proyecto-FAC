# Proyecto FAC: Pipeline de Preprocesamiento, Eliminacion de HUD y Denoising en Video FLIR

Pipeline modular y reproducible disenado para la restauracion y mejora de videos infrarrojos/termicos (FLIR) con telemetria HUD (Heads-Up Display), optimizado para ejecutarse en el cluster HPC Hypatia mediante el gestor de trabajos Slurm.

---

## Estado actual e integracion con el pipeline unificado (2026-12-07)

Este repositorio es la etapa 01 (limpieza) de un pipeline de tres etapas. Las otras dos son la
particion del dataset sin fuga de informacion (`flir-leakage-pipeline`) y la segmentacion panoptica
(`proyecto-segementacion-panoptica`). El repositorio
[`flir-integrated-pipeline`](https://github.com/Kazzu00/flir-integrated-pipeline) las une: fija este
repo en una revision exacta y llama sus scripts tal como estan, sin copiarlos ni modificarlos.

Las secciones que siguen a esta describen la primera version del proyecto (comparacion de N2N, N2V,
Neighbor2Neighbor y Blind2Unblind sobre el video 1). Se conservan como registro, pero no describen el
flujo con el que se construyo el dataset final. Lo vigente es lo siguiente.

### Flujo vigente

```text
extraer_frames.py -> detectar_regimen_hud.py -> segmentar_hud.py -> limpiar_hud.py (ProPainter)
                  -> denoising.py (un modelo por regimen) -> construir datasets
```

1. `scripts/extraer_frames.py --video <id>`: fotogramas del video registrado en `config/videos.json`.
2. `scripts/detectar_regimen_hud.py`: lee en el HUD de cada fotograma original el regimen del sensor,
   comparando contra las plantillas de `config/plantillas_hud.npz`.
3. `scripts/segmentar_hud.py --video <id>`: mascaras binarias del HUD.
4. `scripts/limpiar_hud.py --video <id>`: quita el HUD con ProPainter (clon externo, GPU).
5. `scripts/denoising.py`: denoising autosupervisado. El modelo elegido para cada regimen esta en
   `config/denoising/ganadores.json`:

| Regimen | Video | Modelo |
|---|---|---|
| A | video 1 | CVF-SID |
| B | video 2 | Frame2Frame adaptado (luminancia de la red, color de la entrada) |
| C | video 3 | PUCA |

   Las imagenes de regimenes minoritarios (34 de 1.116) no pasan por denoising: se conserva la version
   sin HUD.

### Datasets finales

Tres versiones con las mismas 1.116 imagenes, nombres y anotaciones: `dataset_original`,
`dataset_sin_hud` y `dataset_denoised`. Cada una trae `correspondencia.csv`, que ata cada imagen a su
video y fotograma de origen.

Clases (`clases.yaml` del dataset final): 0 vehicle, 1 building, 2 road, 3 river, 4 maquinaria.
Mas abajo este README dice que la clase 4 es SDZI: eso corresponde a la version anterior de las
etiquetas. La etapa de segmentacion panoptica usa otra numeracion (maquinaria = 5); la conversion la
hace el pipeline unificado.

### Deteccion con YOLO11m

`scripts/yolo_comparar_datasets.py` entrena y prueba el mismo YOLO11m con la misma particion sobre las
tres versiones, y `scripts/yolo_bootstrap.py` calcula los intervalos de confianza:

```bash
SPLIT=config/splits/sin_fuga_93grupos.csv sbatch jobs/yolo_comparar_datasets.sbatch
```

`config/splits/sin_fuga_93grupos.csv` es la particion de 93 grupos (777 / 172 / 167) producida por la
etapa 02. No es la particion C10.

### Lo que hay que saber antes de citar resultados

* Exposicion de los modelos de denoising. En la fase 2 (`jobs/lanzar_fase2.sh`, `MARGEN=0`) los
  modelos se entrenaron con todos los fotogramas de cada regimen, sin excluir los cercanos a las
  imagenes del dataset. Son autosupervisados y no usan etiquetas, pero los modelos vieron fotogramas
  vecinos a las imagenes de validacion y de prueba. El comentario inicial de `scripts/denoising.py`
  (margen de 90 fotogramas) describe la ronda anterior.
* ProPainter procesa el video completo por bloques, sin conocer la particion; solo modifica los
  pixeles bajo la mascara del HUD.
* Los pesos de los modelos y los datasets no estan en Git.
* `requirements.txt` no incluye `ultralytics`, que hace falta para los scripts de YOLO.
* Los archivos `jobs/grid_search_experimentos.sbatch` y `jobs/denoising_n2n_n2v.sbatch` que se
  mencionan mas abajo ya no existen en el repositorio.

### Recursos para correr la limpieza en otro equipo

Los pesos no estan en Git. Para correr la limpieza en cualquier equipo con GPU NVIDIA y CUDA hacen
falta estos archivos, que se verifican por su SHA-256:

| Archivo | Origen | SHA-256 |
|---|---|---|
| `ProPainter/weights/raft-things.pth` | Pesos oficiales de ProPainter (release v0.1.0 de sczhou/ProPainter) | ver `SHA256SUMS.txt` del paquete |
| `ProPainter/weights/recurrent_flow_completion.pth` | Pesos oficiales de ProPainter | ver `SHA256SUMS.txt` del paquete |
| `ProPainter/weights/ProPainter.pth` | Pesos oficiales de ProPainter | ver `SHA256SUMS.txt` del paquete |
| Regimen A, CVF-SID: `modelo.pt` | Entrenado en este proyecto (paso 12.000) | `d002b8fe4b878494af40c7dd4beca6d31d9532341cf7115183a0d46cf87a5ddf` |
| Regimen B, Frame2Frame: `modelo.pt` | Entrenado en este proyecto (paso 5.000) | `4c74d9e9de12eba453495537311ee505caf015cbb3f56cb96c4bc4913e9a8bc2` |
| Regimen C, PUCA: `modelo.pt` | Entrenado en este proyecto (paso 2.000) | `3a734fd9d3630f46687d2ca3ee21415fd2aa786afbb94369009482a0ba3bcb04` |

`jobs/empaquetar_recursos_limpieza.sbatch` junta en un solo tar los pesos, las configuraciones, la
tabla de regimenes, el entorno (`pip freeze`, versiones de Torch y CUDA) y una lista SHA-256 de las
mascaras HUD, sin imagenes. El tar es privado y se comparte por fuera de Git.

Para un video nuevo, el pipeline integrado lee el regimen en el HUD de cada fotograma y aplica el
modelo ya elegido para ese regimen, sin reentrenar. Si aparece un regimen desconocido o minoritario,
lo marca y conserva la version sin HUD. La calidad de la limpieza se revisa sin etiquetas con el
porcentaje de HUD quitado, la reduccion de grano, los bordes conservados (percentil 25 de al menos
0,8) y el cambio de color. NIQE y BRISQUE no sirven para este fin, porque leen el grano del sensor
como detalle natural.

---

## Tabla de Contenidos
1. [Descripcion General](#descripcion-general)
2. [Arquitectura del Pipeline](#arquitectura-del-pipeline)
3. [Estructura del Repositorio](#estructura-del-repositorio)
4. [Modelos de Denoising Implementados](#modelos-de-denoising-implementados)
5. [Suite Completa de Metricas Sin Referencia](#suite-completa-de-metricas-sin-referencia)
6. [Búsqueda de Hiperparámetros y Experimentos (Grid Search)](#busqueda-de-hiperparametros-y-experimentos-grid-search)
7. [Flujo de Ejecucion en Slurm (Hypatia)](#flujo-de-ejecucion-en-slurm-hypatia)
8. [Comandos de Monitoreo y Utilidades](#comandos-de-monitoreo-y-utilidades)

---

## Descripcion General

Los videos infrarrojos tacticos y aereos presentan dos retos principales para el analisis visual:
1. Presencia de HUD (Telemetria y Simbologia): Textos, miras (crosshairs), brujulas y horizontes artificiales superpuestos que distorsionan las estadisticas de la imagen y los modelos de ruido.
2. Ruido de Sensor Infrarrojo: Ruido termico y estatico inherente a sensores FLIR donde no se dispone de ground truth (imagen limpia de referencia).

Este proyecto aborda ambos retos mediante:
* Extraccion de fotogramas de alta fidelidad.
* Segmentacion morfologica y cromatica de HUD (HSV + analisis temporal).
* Inpainting por video con ProPainter distribuido en multi-GPU.
* Denoising autosupervisado / Zero-Shot evaluando 4 paradigmas 2D de la literatura:
  * Noise2Noise (N2N) con filtrado de movimiento de pares consecutivos.
  * Noise2Void (N2V / N2V2 / StructN2V) para ruido isotropico y en franjas.
  * Neighbor2Neighbor (CVPR 2021) mediante submuestreo de vecinos locales.
  * Blind2Unblind (CVPR 2022) mediante mascaras de visibilidad estructuradas.
* Evaluacion exhaustiva sin referencia: NIQE, BRISQUE, PIQE, estimacion de sigma de ruido ($\sigma$), nitidez laplaciana y retencion de bordes.

---

## Arquitectura del Pipeline

```mermaid
flowchart TD
    A[Video FLIR .mp4 / .avi] --> B[extraer_frames.py]
    B --> C[Frames Originales]
    
    C --> D1[calcular_metricas.py\nSuite Completa: NIQE, BRISQUE, PIQE, Sigma, Nitidez]
    C --> E[segmentar_hud.py]
    E --> F[Mascaras Binarias HUD]
    C --> G[limpiar_hud.py\nProPainter Inpainting]
    F --> G
    G --> H[Frames Sin HUD]
    H --> D2[calcular_metricas.py\nSuite Completa Sin HUD]
    
    C --> I1[pipeline_n2n.py\nModo: original]
    C --> I2[pipeline_n2v.py\nModo: original]
    C --> I3[pipeline_neighbor2neighbor.py\nModo: original]
    C --> I4[pipeline_blind2unblind.py\nModo: original]
    
    H --> J1[pipeline_n2n.py\nModo: sin_hud]
    H --> J2[pipeline_n2v.py\nModo: sin_hud]
    H --> J3[pipeline_neighbor2neighbor.py\nModo: sin_hud]
    H --> J4[pipeline_blind2unblind.py\nModo: sin_hud]
    
    I1 & I2 & I3 & I4 & J1 & J2 & J3 & J4 --> K[calcular_metricas.py]
    K --> L[(resumen_experimentos.xlsx / resumen.xlsx)]
```

---

## Estructura del Repositorio

```text
proyecto-FAC/
├── config/
│   ├── videos.json                        # Registro central de videos, parametros y estados
│   └── videos.lock                        # Control de concurrencia con flock para escrituras
├── scripts/
│   ├── extraer_frames.py                  # Extraccion de fotogramas con OpenCV
│   ├── segmentar_hud.py                   # Deteccion y generacion de mascaras de HUD
│   ├── limpiar_hud.py                     # Inpainting espacio-temporal con ProPainter
│   ├── pipeline_n2n.py                    # Noise2Noise con filtrado de movimiento
│   ├── pipeline_n2v.py                    # Noise2Void (N2V / N2V2 / StructN2V)
│   ├── pipeline_neighbor2neighbor.py      # Neighbor2Neighbor (CVPR 2021)
│   ├── pipeline_blind2unblind.py          # Blind2Unblind (CVPR 2022)
│   └── calcular_metricas.py               # Suite completa NR-IQA (NIQE, BRISQUE, PIQE, Sigma, Nitidez)
├── jobs/
│   ├── grid_search_experimentos.sbatch    # Grid Search automatico de 1000 frames
│   ├── preprocesamiento.sbatch            # Preprocesamiento e inpainting
│   ├── denoising_n2n_n2v.sbatch           # Denoising en paralelo
│   └── logs/                              # Registros de salida de Slurm
├── videos/                                # Datos y reportes (imagenes ignoradas por git)
│   └── video1/
│       ├── resumen.xlsx                   # Resumen consolidado final
│       └── resumen_experimentos.xlsx      # Matriz de comparacion de hiperparametros
└── README.md
```

---

## Modelos de Denoising Implementados

1. Noise2Noise (N2N):
   * Utiliza pares de fotogramas consecutivos $(t, t+1)$.
   * Incluye filtrado de movimiento mediante flujo óptico Farneback para descartar giros bruscos de cámara y evitar que la red aprenda la identidad.
2. Noise2Void (N2V / N2V2 / StructN2V):
   * Red de punto ciego (*blind-spot*). Soporta N2V2 (interpolación suave local) y StructN2V (enmascaramiento horizontal para eliminar *striping* en FLIR).
3. Neighbor2Neighbor (CVPR 2021):
   * Genera subpares de entrenamiento a partir de una única imagen mediante un muestreador de celdas $2\times 2$ y regularización de varianza.
4. Blind2Unblind (CVPR 2022):
   * Utiliza una máscara de visibilidad estructurada y pérdida de consistencia para preservar bordes finos.

---

## Suite Completa de Metricas Sin Referencia

Al no disponer de imagen limpia de referencia (*Ground Truth*), se calcula un conjunto balanceado de métricas:
* NIQE (↓) y BRISQUE (↓): Calidad estadística espacial natural.
* PIQE (↓): Evaluación perceptual enfocada en artefactos de bloque y distorsiones locales.
* Sigma de Ruido $\sigma_{\text{ruido}}$ (↓): Estimación directa de la desviación estándar del ruido en altas frecuencias mediante *Median Absolute Deviation* (MAD).
* Nitidez Laplaciana y Retención de Nitidez: Varianza del Laplaciano respecto al fotograma original para asegurar que el modelo no esté aplicando un desenfoque excesivo.

---

## Busqueda de Hiperparametros y Experimentos (Grid Search)

Para comparar y optimizar todas las arquitecturas en un subconjunto de 1,000 frames antes de procesar el video completo, ejecuta:

```bash
sbatch jobs/grid_search_experimentos.sbatch video1 1000 15 300
```

Este job evalúa de manera automática:
* N2N con filtrado estricto vs sin filtro.
* N2N con tasas de aprendizaje $10^{-4}$, $3\cdot 10^{-4}$, $10^{-3}$ y profundidades 3 vs 4.
* N2V clásico vs N2V2 vs StructN2V (horizontal).
* Neighbor2Neighbor y Blind2Unblind.
* El impacto del orden: Denoising sobre original vs Denoising sobre frames sin HUD.
* Consolida toda la tabla comparativa con métricas en `videos/video1/resumen_experimentos.xlsx`.

---

## Comandos de Monitoreo y Utilidades

### Consultar estado de trabajos en Hypatia:
```bash
squeue -u $USER -o "%.18i %.12P %.24j %.12u %.2t %.10M %.4D %R"
```

### Monitorear el Grid Search en tiempo real:
```bash
tail -n 100 -F jobs/logs/grid_search_*.out
```

---

## Datasets de deteccion: `dataset_original` y `dataset_sin_hud`

Ambos datasets tienen exactamente las mismas imagenes, nombres y anotaciones; solo cambia si el frame tiene HUD o no.

* `datasets/dataset_original` (1.116 imagenes, 6.088 cajas, 5 clases): cada imagen es el frame exacto de uno de los 3 videos, encontrado por matching contra los frames originales.
  * `images/<video>_<frame>_<segundo>.png`: `frame` cuenta a los fps originales desde 1 (igual que `videos/<video>/frames_originales/frame_N.png`); `segundo = (frame - 1) / fps`.
  * `labels/*.txt`: YOLO (`clase cx cy w h`). Clases: 0 vehicle, 1 building, 2 road, 3 river, 4 SDZI (*Soil Disturbance Zones of Interest*).
  * `correspondencia.csv` / `.xlsx`: para cada imagen, video, frame, segundo, dataset de procedencia (`dataset_split_completo`, `Adendo` o `yolo_dataset`), nombre original y como se verifico.
  * `_referencia_origen/images/`: copia de la imagen tal como venia en su dataset de procedencia (solo para revision).
* `datasets/dataset_sin_hud`: se genera en Hypatia tomando el mismo frame de `videos/<video>/frames_sin_hud`:

```bash
sbatch jobs/construir_dataset_sin_hud.sbatch
# Por defecto MODO=compuesto: resolucion original, solo se reemplazan los pixeles del HUD.
# Alternativas: MODO=reescalar o MODO=nativo (frames_sin_hud a 960x540).
# MODO=reescalar sbatch jobs/construir_dataset_sin_hud.sbatch
```

Para el video 3 (clip de 23.315 frames repetido 8 veces): `python scripts/contar_frames_video3.py` cuenta los frames por carpeta y verifica la repeticion; con `--limpiar` borra los frames > 23.315.

El script (`scripts/construir_dataset_sin_hud.py`) verifica cada imagen contra `frames_originales` antes de copiar el frame sin HUD y deja la trazabilidad en `dataset_sin_hud/correspondencia.csv` (y `faltantes.csv` si algo no se pudo generar).

### Revision visual (3 vistas: origen | dataset_original | dataset_sin_hud)

```bash
# Ventana (PC local o ssh -X): flechas para avanzar/retroceder, b oculta cajas, g salta a una imagen
python scripts/revisar_dataset_3_vistas.py --original datasets/dataset_original --sin-hud datasets/dataset_sin_hud
# Sin pantalla: exporta un JPG por imagen
python scripts/revisar_dataset_3_vistas.py --original datasets/dataset_original --sin-hud datasets/dataset_sin_hud --exportar datasets/revision_3_vistas
```
