import cv2
import numpy as np
import glob

#1. CONFIGURACIÓN

#SELECCIÓN DE OBJETO
# Cambiar variable para elegir entre caja roja granate o cilindro azul
# True = Caja Roja Granate
# False = Cilindro Azul
PROCESAR_CAJA_ROJA = True
# ---------------------------

#Parámetros generales
PATRON_SIZE = (6, 9)
RUTA_IMAGENES_CALIBRACION = 'calib*.jpg'
IMG_PATRON_P1 = 'P1_patron.jpg'
IMG_PATRON_P2 = 'P2_patron.jpg'
#Medida real en mm del lado de un cuadrado del tablero.
escala_patron_mm = 25 

#Parámetros de la caja roja granate ---
IMG_OBJETO_P1_CAJA = 'P1_prisma.jpg'
IMG_OBJETO_P2_CAJA = 'P2_prisma.jpg'
LOWER_RED_1 = np.array([0, 100, 100])
UPPER_RED_1 = np.array([10, 255, 255])
LOWER_RED_2 = np.array([170, 100, 100])
UPPER_RED_2 = np.array([180, 255, 255])

# Parámetros del cilindro azul 
IMG_OBJETO_P1_CILINDRO = 'P1_cilindro.jpg'
IMG_OBJETO_P2_CILINDRO = 'P2_cilindro.jpg'
LOWER_BLUE = np.array([29, 0, 40])
UPPER_BLUE = np.array([179, 255, 255])

#Parámetros de clasificación 
UMBRAL_ALTURA_BAJA = 25.0  #objetos de menos de 2.5 cm
UMBRAL_ALTURA_ALTA = 40.0  #objetos de más de 4 cm

#2.FUNCIONES AUXILIARES
def definir_puntos_objeto(patron_size):
    puntos_objeto = np.zeros((patron_size[0] * patron_size[1], 3), np.float32)
    puntos_objeto[:, :2] = np.mgrid[0:patron_size[1], 0:patron_size[0]].T.reshape(-1, 2)
    return puntos_objeto

def calibrar_camara(rutas_imagenes, patron_size):
    print("Iniciando calibración de la cámara...")
    puntos_objeto = definir_puntos_objeto(patron_size)
    objpoints, imgpoints = [], []
    images = glob.glob(rutas_imagenes)
    if not images:
        print(f"No se han encontrado imágenes en la ruta: {rutas_imagenes}")
        return None, None
    img_size = None
    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None: img_size = gray.shape[::-1]
        ret, corners = cv2.findChessboardCorners(gray, (patron_size[1], patron_size[0]), None)
        if ret:
            objpoints.append(puntos_objeto)
            # Mejora en la posición de las esquinas
            corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            imgpoints.append(corners_subpix)
    if not objpoints:
        print("No se pudo detectar el patrón en ninguna imagen.")
        return None, None
    ret, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_size, None, None)
    if ret:
        print("Calibración completada con éxito.")
        return K, dist
    else:
        print("La calibración ha fallado.")
        return None, None

def obtener_matriz_proyeccion(img_patron_path, K, dist, patron_size):
    puntos_objeto = definir_puntos_objeto(patron_size)
    img = cv2.imread(img_patron_path)
    if img is None:
        print(f"Error: No se pudo cargar la imagen {img_patron_path}")
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, (patron_size[1], patron_size[0]), None)
    if not ret: return None
    #Mayor precisión en la pose
    corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    ret, rvec, tvec = cv2.solvePnP(puntos_objeto, corners_subpix, K, dist)
    if not ret: return None
    
    R_original, _ = cv2.Rodrigues(rvec)
    #Z altura
    R_correccion = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
    R_corregida = R_original @ R_correccion
    RT = np.concatenate([R_corregida, tvec], axis=-1)
    P = K @ RT
    return P

def detectar_centroide_objeto(img_path, K, dist, lower_ranges, upper_ranges):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: No se ha podido cargar la imagen {img_path}")
        return None, None
        
    img_undistorted = cv2.undistort(img, K, dist, None, K)
    hsv = cv2.cvtColor(img_undistorted, cv2.COLOR_BGR2HSV)
    
    total_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for i in range(len(lower_ranges)):
        mask_part = cv2.inRange(hsv, lower_ranges[i], upper_ranges[i])
        total_mask = cv2.bitwise_or(total_mask, mask_part)

    #Eliminar ruido
    kernel = np.ones((5,5),np.uint8)
    total_mask = cv2.morphologyEx(total_mask, cv2.MORPH_OPEN, kernel)
    total_mask = cv2.morphologyEx(total_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(total_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, img_undistorted
    
    largest_contour = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest_contour)
    if M["m00"] == 0: return None, img_undistorted
    
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    
    #Visualizar
    cv2.circle(img_undistorted, (cx, cy), 10, (0, 255, 0), 2)
    cv2.drawContours(img_undistorted, [largest_contour], -1, (0, 255, 0), 2)
    cv2.putText(img_undistorted, "Centroide", (cx - 40, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    return (cx, cy), img_undistorted

def triangular_punto(punto1, punto2, P1, P2):
    A = np.array([
        (punto1[0] * P1[2, :] - P1[0, :]),
        (punto1[1] * P1[2, :] - P1[1, :]),
        (punto2[0] * P2[2, :] - P2[0, :]),
        (punto2[1] * P2[2, :] - P2[1, :])
    ])
    _, _, Vh = np.linalg.svd(A)
    p = Vh[-1]
    return p[:3] / p[3]

def redimensionar_para_mostrar(frame, ancho_deseado=800):
    if frame is None or frame.shape[1] == 0: return None
    ratio = ancho_deseado / frame.shape[1]
    dimensiones = (ancho_deseado, int(frame.shape[0] * ratio))
    return cv2.resize(frame, dimensiones, interpolation=cv2.INTER_AREA)

#3.MAIN DEL SCRIPT
if __name__ == "__main__":
    K, dist = calibrar_camara(RUTA_IMAGENES_CALIBRACION, PATRON_SIZE)
    if K is not None:
        print("\nCalculando matrices de proyección...")
        P1 = obtener_matriz_proyeccion(IMG_PATRON_P1, K, dist, PATRON_SIZE)
        P2 = obtener_matriz_proyeccion(IMG_PATRON_P2, K, dist, PATRON_SIZE)
        
        if P1 is not None and P2 is not None:
            if PROCESAR_CAJA_ROJA:
                print("\nProcesando: Caja Roja...")
                img_obj_p1_path, img_obj_p2_path = IMG_OBJETO_P1_CAJA, IMG_OBJETO_P2_CAJA
                color_lower, color_upper = [LOWER_RED_1, LOWER_RED_2], [UPPER_RED_1, UPPER_RED_2]
            else:
                print("\nProcesando: Cilindro Azul...")
                img_obj_p1_path, img_obj_p2_path = IMG_OBJETO_P1_CILINDRO, IMG_OBJETO_P2_CILINDRO
                color_lower, color_upper = [LOWER_BLUE], [UPPER_BLUE]

            print("\nDetectando centroide del objeto...")
            centroide1, img1_vis = detectar_centroide_objeto(img_obj_p1_path, K, dist, color_lower, color_upper)
            centroide2, img2_vis = detectar_centroide_objeto(img_obj_p2_path, K, dist, color_lower, color_upper)

            if centroide1 and centroide2:
                print(f"Centroide detectado en vista 1: {centroide1}")
                print(f"Centroide detectado en vista 2: {centroide2}")
                print("\nRealizando triangulación...")
                
                punto_3d_patron = triangular_punto(centroide1, centroide2, P1, P2)
                punto_3d_mm = punto_3d_patron * escala_patron_mm
                
                altura_real_mm = punto_3d_mm[2]
                
                print(f"\nRESULTADO")
                print(f"Coordenadas 3D (X,Y,Z) en mm: ({punto_3d_mm[0]:.2f}, {punto_3d_mm[1]:.2f}, {punto_3d_mm[2]:.2f})")
                print(f"Altura TOTAL del objeto: {altura_real_mm:.2f} mm") 

                clasificacion = "Altura desconocida"
                if altura_real_mm < 0:
                    clasificacion = "ERROR: Altura negativa"
                elif altura_real_mm < UMBRAL_ALTURA_BAJA:
                    clasificacion = "Objeto BAJO"
                elif altura_real_mm < UMBRAL_ALTURA_ALTA:
                    clasificacion = "Objeto MEDIO"
                else:
                    clasificacion = "Objeto ALTO"
                print(f"Clasificación del objeto: {clasificacion}")
                print(f"----------------------\n")

                img1_display = redimensionar_para_mostrar(img1_vis)
                img2_display = redimensionar_para_mostrar(img2_vis)
                
                if img1_display is not None and img2_display is not None:
                    # Crear una imagen combinada para mostrar lado a lado
                    vista_combinada = np.hstack((img1_display, img2_display))
                    cv2.imshow("Vista 1  ---  Vista 2", vista_combinada)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                else:
                    print("No se han podido generar las imágenes de visualización.")

            else:
                print("Error: No se ha podido detectar el centroide en una o ambas imágenes.")
        else:
            print("Error: No se han podido calcular las matrices de proyección P1 o P2.")
