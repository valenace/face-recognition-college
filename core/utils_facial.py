import cv2
import numpy as np


def aplicar_clahe(imagen):
    if imagen is None or imagen.size == 0:
        return imagen
    try:
        lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ecualizado = clahe.apply(l)
        lab_mejorado = cv2.merge((l_ecualizado, a, b))
        return cv2.cvtColor(lab_mejorado, cv2.COLOR_LAB2BGR)
    except Exception:
        return imagen


def embedding_facial(recognizer, imagen, landmarks):
    """Embedding normalizado (512,) con el mismo preprocesado en registro e inferencia."""
    img_limpia = aplicar_clahe(imagen)
    return recognizer.get_normalized_embedding(img_limpia, landmarks).flatten()


def es_imagen_borrosa(imagen, umbral=80):
    if imagen is None or imagen.size == 0:
        return True
    gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score < umbral


def difuminar_rostros(imagen, cajas, radio=0.45, ksize_min=15, ksize_max=81):
    """Difumina suavemente las caras indicadas por las cajas (x1, y1, x2, y2).

    Se usa para la evidencia de las sesiones: el rostro queda como una region
    borrosa, suficiente para revisar la escena sin exponer la identidad. El
    tamano del desenfoque es proporcional a la cara y el borde es eliptico, para
    que no se note el rectangulo del recorte.

    `radio` es la fraccion del ancho/alto de la cara que se usa como kernel.
    """
    if imagen is None or getattr(imagen, "size", 0) == 0:
        return imagen

    salida = imagen.copy()
    alto_img, ancho_img = salida.shape[:2]

    for caja in cajas:
        x1, y1, x2, y2 = (int(round(v)) for v in caja[:4])
        ancho, alto = x2 - x1, y2 - y1
        if ancho <= 0 or alto <= 0:
            continue

        # Un poco de margen para cubrir menton y pelo.
        mx, my = int(ancho * 0.15), int(alto * 0.20)
        x1, y1 = max(0, x1 - mx), max(0, y1 - my)
        x2, y2 = min(ancho_img, x2 + mx), min(alto_img, y2 + my)
        if x2 - x1 <= 1 or y2 - y1 <= 1:
            continue

        kernel = int(max(ancho, alto) * radio)
        kernel = max(ksize_min, min(ksize_max, kernel))
        if kernel % 2 == 0:
            kernel += 1

        roi = salida[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        borroso = cv2.GaussianBlur(roi, (kernel, kernel), 0)

        # Mascara eliptica con borde suave para mezclar sin costuras.
        mascara = np.zeros(roi.shape[:2], dtype=np.uint8)
        cv2.ellipse(
            mascara,
            (roi.shape[1] // 2, roi.shape[0] // 2),
            (max(1, roi.shape[1] // 2), max(1, roi.shape[0] // 2)),
            0, 0, 360, 255, -1,
        )
        suavizado = max(3, kernel // 2)
        if suavizado % 2 == 0:
            suavizado += 1
        mascara = cv2.GaussianBlur(mascara, (suavizado, suavizado), 0)
        alfa = (mascara.astype(np.float32) / 255.0)[..., None]

        salida[y1:y2, x1:x2] = (borroso * alfa + roi * (1.0 - alfa)).astype(np.uint8)

    return salida


def difuminar_region(imagen, caja, sigma=None, pasadas=2, margen=0.12):
    """Difumina una región con un gaussiano de sigma explícito.

    Se usa para las capturas de evidencia: permite aplicar la regla de
    privacidad por persona (media para Carlos, fuerte para el resto) sin
    depender del tamaño del kernel. `margen` amplía la caja para cubrir pelo y
    mentón; `pasadas` repite el desenfoque para que no quede detalle.
    """
    if imagen is None or getattr(imagen, "size", 0) == 0:
        return imagen

    alto_img, ancho_img = imagen.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in caja[:4])
    ancho, alto = x2 - x1, y2 - y1
    if ancho <= 0 or alto <= 0:
        return imagen

    if sigma is None:
        sigma = max(14.0, ancho / 4.0)
    sigma = max(1.0, float(sigma))

    mx, my = ancho * margen, alto * margen
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    x2, y2 = min(ancho_img, int(x2 + mx)), min(alto_img, int(y2 + my))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return imagen

    salida = imagen.copy()
    roi = salida[y1:y2, x1:x2]
    for _ in range(max(1, int(pasadas))):
        roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
    salida[y1:y2, x1:x2] = roi
    return salida


def alinear_rostro(frame, landmarks_5pts, target_size=(224, 224)):
    if landmarks_5pts is None or len(landmarks_5pts) < 2:
        return None

    ojo_izq = landmarks_5pts[0]
    ojo_der = landmarks_5pts[1]

    dx = float(ojo_der[0] - ojo_izq[0])
    dy = float(ojo_der[1] - ojo_izq[1])

    angulo = np.degrees(np.arctan2(dy, dx))
    centro_ojos = (
        int((ojo_izq[0] + ojo_der[0]) / 2),
        int((ojo_izq[1] + ojo_der[1]) / 2),
    )

    dist_ojos = np.sqrt(dx**2 + dy**2)
    if dist_ojos < 10:
        return None

    h, w = frame.shape[:2]
    M = cv2.getRotationMatrix2D(centro_ojos, angulo, 1.0)
    frame_rotado = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_CUBIC)

    ancho_crop = int(dist_ojos * 4.5)
    alto_crop = int(dist_ojos * 5.5)

    start_x = max(0, int(centro_ojos[0] - ancho_crop // 2))
    start_y = max(0, int(centro_ojos[1] - alto_crop * 0.4))
    end_x = min(w, start_x + ancho_crop)
    end_y = min(h, start_y + alto_crop)

    rostro_alineado = frame_rotado[start_y:end_y, start_x:end_x]

    if rostro_alineado.size > 0 and rostro_alineado.shape[0] > 50:
        try:
            return cv2.resize(rostro_alineado, target_size)
        except Exception:
            return None
    return None
