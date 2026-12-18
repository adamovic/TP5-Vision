"""Implémentations explicites des calculs demandés dans l'énoncé."""

import cv2
import numpy as np

COORDS_LBP = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))

PATCH_LBP = np.array([[30, 80, 45], [20, 45, 90], [45, 10, 55]])
IMAGE_GLCM = np.array([[0, 0, 1, 1], [1, 1, 2, 2], [0, 1, 2, 2]], dtype=np.uint8)
IMAGE_SIFT = np.array([
    [62, 73, 83, 101, 110, 98], [78, 88, 82, 120, 126, 110],
    [81, 89, 94, 130, 127, 124], [92, 78, 87, 141, 135, 119],
    [88, 86, 103, 136, 133, 129], [79, 97, 109, 123, 136, 142],
], dtype=np.float64)
IMAGE_HARRIS = np.array([
    [0, 0, 0, 0, 0], [0, 200, 200, 200, 200], [0, 200, 200, 200, 200],
    [0, 200, 200, 200, 200], [0, 200, 200, 200, 200],
], dtype=np.float64)


def calculer_lbp(fenetre):
    fenetre = np.asarray(fenetre)
    if fenetre.shape != (3, 3):
        raise ValueError("Le voisinage LBP doit être de taille 3x3.")
    centre = fenetre[1, 1]
    binaire = ''.join('1' if fenetre[y, x] >= centre else '0' for y, x in COORDS_LBP)
    return binaire, int(binaire, 2)


def calculer_glcm_horizontale(img, nb_niveaux=3):
    img = np.asarray(img)
    if img.ndim != 2 or not np.issubdtype(img.dtype, np.integer):
        raise ValueError("L'image doit être une matrice d'entiers à deux dimensions.")
    if nb_niveaux <= 0 or np.any(img < 0) or np.any(img >= nb_niveaux):
        raise ValueError("Les pixels doivent être compris entre 0 et nb_niveaux - 1.")
    matrice = np.zeros((nb_niveaux, nb_niveaux), dtype=np.uint64)
    for y in range(img.shape[0]):
        for x in range(img.shape[1] - 1):
            matrice[img[y, x], img[y, x + 1]] += 1
    return matrice


def gradients_sift(image):
    """Convolution Sobel, puis région valide : pas de dépendance au bord OpenCV."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 3:
        raise ValueError("L'image doit mesurer au moins 3x3.")
    hy = np.array([[1], [2], [1]], dtype=np.float64)
    hx = np.array([[-1, 0, 1]], dtype=np.float64)
    mx, my = hy @ hx, hx.T @ hy.T
    ix = cv2.filter2D(image, -1, np.flip(mx))[1:-1, 1:-1]
    iy = cv2.filter2D(image, -1, np.flip(my))[1:-1, 1:-1]
    return mx, my, ix, iy, np.hypot(ix, iy), np.degrees(np.arctan2(iy, ix)) % 360


def harris(image, centre=(2, 2), k=0.05, seuil=1e-9):
    """Matrice de structure non pondérée sur 3x3, R et type de région.

    Le centre doit laisser deux pixels jusqu'aux bords pour calculer les Sobel
    de la fenêtre sans extrapolation. Le seuil est exprimé en unités de R.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or len(centre) != 2:
        raise ValueError("Image 2D et coordonnées (ligne, colonne) requises.")
    y, x = centre
    if not (2 <= y < image.shape[0] - 2 and 2 <= x < image.shape[1] - 2):
        raise ValueError("Le centre doit être à au moins deux pixels du bord.")
    if not 0 < k < 0.25 or seuil < 0:
        raise ValueError("k doit être dans ]0, 0.25[ et le seuil positif ou nul.")
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sy = sx.T
    ix = cv2.filter2D(image, -1, np.flip(sx))[y-1:y+2, x-1:x+2]
    iy = cv2.filter2D(image, -1, np.flip(sy))[y-1:y+2, x-1:x+2]
    m = np.array([[np.sum(ix * ix), np.sum(ix * iy)],
                  [np.sum(ix * iy), np.sum(iy * iy)]])
    det = np.linalg.det(m)
    trace = np.trace(m)
    score = det - k * trace**2
    nature = 'COIN' if score > seuil else 'CONTOUR' if score < -seuil else 'RÉGION HOMOGÈNE'
    return m, det, trace, score, nature
