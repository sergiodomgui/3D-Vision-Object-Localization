# 3D-Vision-Object-Localization


Este proyecto ha sido desarrollado para la asignatura de **Visión por Computador en la Industria** del **Máster Universitario en Automática e Informática Industrial** (UPV).

## Descripción del Proyecto
El objetivo es localizar el centroide de objetos (prismas y cilindros) en una escena tridimensional utilizando dos metodologías principales:

### 1. Localización mediante Homografía
* **Calibración**: Uso de un tablero de ajedrez (9x6 esquinas, casilla de 25 mm) para obtener la relación entre píxeles y coordenadas de mundo.
* **Procesamiento**: Segmentación del objeto en espacio de color HSV, aplicación de operaciones morfológicas (erosión/dilatación) y cálculo de momentos.
* **Transformación**: Uso de la matriz de homografía para proyectar el centroide de la imagen a coordenadas reales en milímetros.

### 2. Localización mediante Estereovisión
* **Calibración Intrínseca**: Obtención de la matriz de la cámara y coeficientes de distorsión.
* **Triangulación 3D**: Uso de dos vistas y la función `solvePnP` para obtener la pose de la cámara, permitiendo reconstruir la posición tridimensional (X, Y, Z) mediante SVD.
* **Clasificación**: El sistema clasifica automáticamente el objeto según su altura (componente Z):
  * **BAJO**: Altura < 25 mm (ej. cilindro azul).
  * **ALTO**: Altura > 40 mm (ej. caja roja).

