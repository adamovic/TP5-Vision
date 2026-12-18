"""Exécution de tous les exercices : python -m tp5."""

import argparse
import numpy as np
from skimage.feature import graycomatrix
from .algorithmes import (PATCH_LBP, IMAGE_GLCM, IMAGE_SIFT, IMAGE_HARRIS,
                          calculer_lbp, calculer_glcm_horizontale, gradients_sift, harris)
from .classification import experimenter


def main():
    parser = argparse.ArgumentParser(description='Exécuter les cinq parties du TP.')
    parser.add_argument('--sortie', default='resultats', help='Dossier des figures et mesures')
    args = parser.parse_args()
    np.set_printoptions(precision=2, suppress=True)
    print('LBP :', calculer_lbp(PATCH_LBP))
    print('LBP après +20 :', calculer_lbp(PATCH_LBP + 20))
    glcm = calculer_glcm_horizontale(IMAGE_GLCM)
    reference = graycomatrix(IMAGE_GLCM, distances=[1], angles=[0], levels=3, symmetric=False, normed=False)[:, :, 0, 0]
    print('GLCM :\n', glcm, '\nIdentique à scikit-image :', np.array_equal(glcm, reference))
    mx, my, ix, iy, ig, ior = gradients_sift(IMAGE_SIFT)
    for nom, valeur in [('Mx', mx), ('My', my), ('Ix', ix), ('Iy', iy), ('Module Ig', ig), ('Orientation Ior', ior)]:
        print(f'{nom} :\n{valeur}')
    m, det, trace, score, nature = harris(IMAGE_HARRIS)
    print(f'Harris M :\n{m}\nDéterminant : {det:.2f} | Trace : {trace:.2f} | R : {score:.2f} | {nature}')
    resultats = experimenter(args.sortie)
    for nom, mesures in resultats['modeles'].items():
        print(f"{nom}: exactitude {mesures['exactitude']:.2%}, classes les plus confondues {mesures['classes_plus_confondues']}, erreurs {mesures['erreurs_par_classe']}")
    print(f"Figures et mesures enregistrées dans {args.sortie}")


if __name__ == '__main__':
    main()
