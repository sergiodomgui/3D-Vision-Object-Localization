import cv2
import numpy as np

def redimensionar_para_mostrar(imagen, ancho_deseado):
    #Redimensionar imagen para que no se vea tan grande
    h, w = imagen.shape[:2]
    ratio = ancho_deseado / float(w)
    dimensiones = (ancho_deseado, int(h * ratio))
    return cv2.resize(imagen, dimensiones, interpolation=cv2.INTER_AREA)

#CONFIGURACIÓN PRINCIPAL

# 1. Parámetros del tablero de ajedrez
CHESSBOARD_DIMS = (6, 9)
SQUARE_SIZE_MM = 25

# 2. Nombres de las imágenes
CHESSBOARD_IMAGE_PATH = 'imagen_tablero.jpg'
OBJECT_IMAGE_PATH = 'objeto_prisma.jpg'
# OBJECT_IMAGE_PATH = 'objeto_cilindro.jpg'

# 3. Parámetros de Detección de color (HSV)
COLOR_NAME = "Granate"
LOWER_COLOR = np.array([0, 102, 70])
UPPER_COLOR = np.array([179, 235, 175])

# COLOR_NAME = "Azul claro"
# LOWER_COLOR = np.array([65, 0, 12])
# UPPER_COLOR = np.array([168, 243, 255])


# FASE 1: Calibración de la homografía
print("Iniciando FASE 1: Calibración de homografía")
try:
    img_calibracion = cv2.imread(CHESSBOARD_IMAGE_PATH)
    if img_calibracion is None: raise FileNotFoundError
    gray_calibracion = cv2.cvtColor(img_calibracion, cv2.COLOR_BGR2GRAY)
except FileNotFoundError:
    print(f"Error: No se ha encontado el archivo de calibración '{CHESSBOARD_IMAGE_PATH}'.")
    exit()

objp = np.zeros((CHESSBOARD_DIMS[0] * CHESSBOARD_DIMS[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_DIMS[0], 0:CHESSBOARD_DIMS[1]].T.reshape(-1, 2)
objp = objp * SQUARE_SIZE_MM

ret, corners = cv2.findChessboardCorners(gray_calibracion, CHESSBOARD_DIMS, None)
H = None
if ret:
    print(f"Tablero detectado. Se han encontrado {len(corners)} esquinas.")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_subpix = cv2.cornerSubPix(gray_calibracion, corners, (11, 11), (-1, -1), criteria)
    
    pts_src = corners_subpix.reshape(-1, 2)
    pts_dst = objp[:, :2]
    H, status = cv2.findHomography(pts_src, pts_dst)
    
    cv2.drawChessboardCorners(img_calibracion, CHESSBOARD_DIMS, corners_subpix, ret)
    
    # Redimension de la imagen de calibración antes de mostrarla
    img_calibracion_display = redimensionar_para_mostrar(img_calibracion, 1000) # Ancho de 1000 píxeles
    cv2.imshow('Verificacion de Calibracion', img_calibracion_display)
    
    print("Calibración exitosa. Matriz H calculada.")
    print("Pulsa una tecla en la ventana de la imagen para continuar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("ERROR: No se pudo detectar el tablero de ajedrez en la imagen.")
    print("Verifica que la imagen y las dimensiones (CHESSBOARD_DIMS) sean correctas.")
    exit()


#Fase 2: Localización del objeto
print(f"\nIniciando FASE 2: Localización del objeto en '{OBJECT_IMAGE_PATH}' ---")
try:
    img_objeto = cv2.imread(OBJECT_IMAGE_PATH)
    if img_objeto is None: raise FileNotFoundError
except FileNotFoundError:
    print(f"Error: No se ha encontrado el archivo del objeto '{OBJECT_IMAGE_PATH}'.")
    exit()

hsv_objeto = cv2.cvtColor(img_objeto, cv2.COLOR_BGR2HSV)
color_mask = cv2.inRange(hsv_objeto, LOWER_COLOR, UPPER_COLOR)
color_mask = cv2.erode(color_mask, None, iterations=2)
color_mask = cv2.dilate(color_mask, None, iterations=2)
contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

world_centroid_coords = None
if contours:
    c = max(contours, key=cv2.contourArea)
    M = cv2.moments(c)
    if M["m00"] > 0:
        u = int(M["m10"] / M["m00"])
        v = int(M["m01"] / M["m00"])
        pixel_centroid = np.array([[[float(u), float(v)]]], dtype=np.float32)
        world_centroid = cv2.perspectiveTransform(pixel_centroid, H)
        X, Y = world_centroid[0, 0, 0], world_centroid[0, 0, 1]
        world_centroid_coords = (X, Y)
        
        cv2.drawContours(img_objeto, [c], -1, (0, 255, 0), 2)
        cv2.circle(img_objeto, (u, v), 7, (0, 0, 255), -1)
        texto_pixel = f"Pixel: ({u}, {v})"
        texto_mundo = f"Mundo: ({X:.1f}, {Y:.1f}) mm"
        cv2.putText(img_objeto, texto_pixel, (u + 15, v), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img_objeto, texto_mundo, (u + 15, v + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        print(f"Localización CORRECTA para el objeto de color '{COLOR_NAME}'")
        print(f"Coordenadas en el plano de trabajo: X = {X:.2f} mm, Y = {Y:.2f} mm")
    else:
        print("No se ha podido calcular el centroide.")
else:
    print(f"No se ha detectado ningún objeto del color '{COLOR_NAME}' en la imagen.")


# Redimensión de las imágenes finales antes de mostrarlas
img_objeto_display = redimensionar_para_mostrar(img_objeto, 1000)
mascara_display = redimensionar_para_mostrar(color_mask, 1000)

cv2.imshow("Máscara de color", mascara_display)
cv2.imshow("Localizacion final del objeto", img_objeto_display)
print("\nFIN. Pulsar cualquier tecla para salir.")
cv2.waitKey(0)
cv2.destroyAllWindows()