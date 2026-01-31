import cv2
import numpy as np

IMAGE_PATH = 'objeto_cilindro.jpg'

def nothing(x):
    pass

# Carga y redimensiona si es demasiado ancha
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"No se encontró la imagen '{IMAGE_PATH}'")
h, w = img.shape[:2]
if w > 1000:
    scale = 1000 / w
    img = cv2.resize(img, (1000, int(h * scale)), interpolation=cv2.INTER_AREA)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Ventana de controles HSV
cv2.namedWindow("Controles HSV", cv2.WINDOW_NORMAL)
cv2.createTrackbar("H Min", "Controles HSV", 5,   179, nothing)
cv2.createTrackbar("H Max", "Controles HSV", 30,  179, nothing)
cv2.createTrackbar("S Min", "Controles HSV", 40,  255, nothing)
cv2.createTrackbar("S Max", "Controles HSV", 255, 255, nothing)
cv2.createTrackbar("V Min", "Controles HSV", 40,  255, nothing)
cv2.createTrackbar("V Max", "Controles HSV", 255, 255, nothing)

print("Ajusta los valores para encajar el objeto y presiona 'q' para confirmar.")

while True:
    h_min = cv2.getTrackbarPos("H Min", "Controles HSV")
    h_max = cv2.getTrackbarPos("H Max", "Controles HSV")
    s_min = cv2.getTrackbarPos("S Min", "Controles HSV")
    s_max = cv2.getTrackbarPos("S Max", "Controles HSV")
    v_min = cv2.getTrackbarPos("V Min", "Controles HSV")
    v_max = cv2.getTrackbarPos("V Max", "Controles HSV")

    lower = np.array([h_min, s_min, v_min])
    upper = np.array([h_max, s_max, v_max])

    mask = cv2.inRange(hsv, lower, upper)
    cv2.imshow("Imagen Original", img)
    cv2.imshow("Máscara HSV", mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

print("Valores finales:")
print(f"LOWER_COLOR = np.array([{h_min}, {s_min}, {v_min}])")
print(f"UPPER_COLOR = np.array([{h_max}, {s_max}, {v_max}])")
