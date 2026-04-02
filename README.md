# Reconocimiento Asíncrono de Emociones con CNN

Este repositorio contiene el código fuente oficial y la implementación técnica del artículo: **"Optimización Asíncrona de Redes Neuronales Convolucionales para el Reconocimiento de Emociones en Tiempo Real en Entornos de Hardware Limitado"**, presentado en el congreso **COMIA 2026**.

##Descripción del Proyecto
El sistema implementa una arquitectura basada en Redes Neuronales Convolucionales (mediante el framework DeepFace y el dataset FER-2013) para la clasificación de las 7 emociones universales en tiempo real.

El principal aporte de este código es su **pipeline asíncrono y gestión de recursos**, diseñado para ejecutarse fluidamente tanto en hardware con GPU dedicada como en equipos con CPU limitada, previniendo cuellos de botella en la interfaz gráfica y reduciendo el overhead computacional ocioso.

## Características Principales
* **Preprocesamiento Avanzado:** Integración de ecualización adaptativa (CLAHE) y corrección Gamma para mitigar falsos positivos bajo oclusión y deslumbramiento.
* **Inferencia Asíncrona:** Uso de `threading` para separar la captura de video del análisis tensorial, manteniendo la GUI a 30 FPS.
* **Escalabilidad de Hardware:** Detección automática del entorno. Ajusta dinámicamente la escala de la imagen y los fotogramas omitidos (`skip_frames`) dependiendo de si opera en Modo GPU o Modo CPU.
* **Prevención de Inanición de CPU:** Implementación de micro-suspensiones controladas para evitar el *busy-waiting* y el sobreesfuerzo térmico durante las pausas del flujo de video.

## ⚙Requisitos del Sistema
El código fue desarrollado y probado en entornos Linux Fedora. Requiere **Python 3.8 (python usando en el proyecto 3.12.13)**.

Las dependencias principales son:
* `opencv-python`
* `deepface`
* `tensorflow`
* `matplotlib`
* `wordcloud`
* `tf-keras` (Dependiendo de la versión de TensorFlow)
