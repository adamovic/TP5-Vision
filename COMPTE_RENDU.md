# Compte rendu — Extraction de caractéristiques et classification

## Objectif et démarche

L'objectif est d'implémenter les calculs de texture et de points d'intérêt de l'énoncé, puis de comparer deux représentations pour reconnaître les chiffres manuscrits du jeu public Digits. Les résultats ci-dessous proviennent de l'exécution de `python -m tp5`. Le TD n°6 n'étant pas fourni, les valeurs sont vérifiées à partir des données de l'énoncé et, pour la GLCM, par comparaison avec scikit-image.

## 1. Motif binaire local (LBP)

Le centre vaut 45. Les voisins sont parcourus à partir du coin supérieur gauche, dans le sens horaire. Les valeurs supérieures ou égales au centre donnent le code **01111010**, soit **122** en décimal. Un décalage uniforme de +20 donne le même résultat : chaque comparaison entre un voisin et le centre est conservée tant qu'il n'y a ni saturation ni débordement numérique. En contrôle qualité, cette propriété aide à repérer des différences de texture malgré des variations uniformes d'éclairage ; elle ne garantit pas l'invariance aux changements d'éclairage non uniformes ni à la saturation.

## 2. Matrice de cooccurrence (GLCM)

Pour le déplacement d'un pixel vers la droite, sans symétrisation ni normalisation, la matrice obtenue est :

```text
      voisin 0  1  2
pixel 0      1  2  0
      1      0  2  2
      2      0  0  2
```

Elle contient 9 paires, soit 3 lignes × 3 positions de départ, et est exactement égale à `graycomatrix(..., distances=[1], angles=[0], levels=3, symmetric=False, normed=False)`.

## 3. Gradients pour le SIFT simplifié

Les masques sont reconstruits par produit extérieur : `Mx = hy @ hx` et `My = hx.T @ hy.T`. Les masques sont retournés avant `cv2.filter2D`, conformément à l'énoncé, car cette fonction effectue une corrélation. Les valeurs ci-dessous concernent uniquement la zone centrale 4×4 ; les orientations sont en degrés dans [0, 360[ et les coordonnées verticales augmentent vers le bas.

```text
Ix = [[ -42, -133, -148,  29],   Iy = [[-62, -67, -86, -89],
      [ -25, -177, -158,  44],         [  1, -21, -56, -48],
      [ -18, -217, -159,  57],         [-10, -21, -27, -23],
      [ -55, -189, -135,  17]]         [-47, -45,  13,  -7]]

Module ≈ [[74.89, 148.92, 171.17, 93.61],
          [25.02, 178.24, 167.63, 65.12],
          [20.59, 218.01, 161.28, 61.47],
          [72.35, 194.28, 135.62, 18.38]]

Angle ≈ [[235.89, 206.74, 210.16, 288.05],
         [177.71, 186.77, 199.52, 312.51],
         [209.05, 185.53, 189.64, 338.03],
         [220.52, 193.39, 174.50, 337.62]]
```

Un filtre séparable de taille k×k s'applique en deux passes 1D, soit environ 2k multiplications par pixel au lieu de k² pour un filtre 2D direct. L'économie devient plus importante quand la taille du filtre et celle de l'image augmentent. Ce calcul constitue une étape simplifiée et ne réalise pas à lui seul le SIFT complet.

## 4. Réponse de Harris

Les gradients Sobel sont calculés par convolution, puis leurs produits sont sommés sur la fenêtre 3×3 autour du pixel (2, 2), indices commençant à zéro :

```text
M = [[1 640 000,   360 000],
     [  360 000, 1 640 000]]
det(M) = 2 560 000 000 000
trace(M) = 3 280 000
R = det(M) - 0,05 × trace(M)² = 2 022 080 000 000
```

La réponse positive indique un **coin**. Une réponse négative indique un contour et une réponse proche de zéro une région homogène. Le seuil numérique utilisé ici est une tolérance absolue ; pour d'autres images, il doit être adapté à l'échelle des intensités et à la méthode de calcul.

## 5. Classification Digits : LBP et pixels bruts

Le jeu Digits contient 1 797 images 8×8 de chiffres 0 à 9. Chaque image est décrite par un histogramme LBP uniforme normalisé à 10 cases, avec P=8 et R=1. Les pixels sont convertis en entiers avant le calcul LBP. La comparaison utilise les mêmes indices pour les deux représentations : séparation stratifiée 80/20, graine 42, soit 1 437 images d'entraînement et 360 de test. Les deux classificateurs sont des `SVC(kernel='rbf', C=10, gamma='scale')` ; aucun réglage sur le jeu de test n'est effectué.

| Représentation | Caractéristiques | Exactitude sur le test | Erreurs |
|---|---:|---:|---:|
| Histogramme LBP uniforme | 10 | 36,11 % | 230 / 360 |
| Pixels bruts | 64 | 99,44 % | 2 / 360 |

Pour LBP, la classe réelle **5** comporte le plus d'erreurs : **35 sur 37**. Les nombres d'erreurs par classe réelle de 0 à 9 sont respectivement 9, 7, 25, 26, 26, 35, 26, 24, 21 et 31. Pour les pixels bruts, les classes 8 et 9 ont chacune une erreur. Les matrices complètes et le rapport de classification figurent dans `resultats/mesures.json` ; les figures sont dans `resultats/`.

L'histogramme global LBP résume la fréquence de motifs locaux mais perd leur position dans l'image. Cette perte d'information spatiale est particulièrement pénalisante pour distinguer des chiffres de seulement 8×8 pixels. La comparaison concerne cette séparation et ces paramètres : elle ne démontre pas que les pixels bruts seront toujours meilleurs pour d'autres images ou d'autres descripteurs.

## Vérification et reproductibilité

Les tests contrôlent le LBP et sa stabilité après +20, la GLCM contre scikit-image, les gradients contre une convolution explicite, la matrice de Harris et la normalisation de l'histogramme. Les exemples affichés proviennent bien des indices de test associés aux étiquettes et prédictions présentées. Les versions des bibliothèques peuvent entraîner de petites différences numériques ; la séparation est fixée pour faciliter la reproduction.
