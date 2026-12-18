# TP 5 — Descripteurs de texture et classification SVM

Projet de vision artificielle réalisé à partir de l'énoncé fourni. Il comprend les calculs manuels du LBP, de la GLCM horizontale, des gradients de Sobel utilisés dans SIFT et de la réponse de Harris, puis une classification du jeu de données Digits avec un SVM.

## Installation et exécution

Avec Python 3.10 ou plus récent :

```bash
python -m venv .venv
```

Activer l'environnement (`.venv\Scripts\Activate.ps1` sous PowerShell ou `source .venv/bin/activate` sous macOS/Linux), puis :

```bash
python -m pip install -r requirements.txt
python -m tp5
python -m unittest discover -s tests -v
```

La commande principale affiche les calculs et crée `resultats/mesures.json`, `resultats/matrices_confusion.png` et `resultats/exemples_predictions.png`. Un autre dossier de sortie peut être indiqué avec `python -m tp5 --sortie chemin`. Le jeu Digits est inclus dans scikit-learn et ne nécessite pas de téléchargement.

## Contenu

- `tp5/algorithmes.py` : LBP 3×3, GLCM directionnelle, gradients et Harris.
- `tp5/classification.py` : histogrammes LBP uniformes et comparaison des deux SVM sur les mêmes exemples de test.
- `tp5/__main__.py` : exécution complète des cinq parties.
- `tests/test_tp5.py` : contrôles numériques et comparaison avec scikit-image.
- `COMPTE_RENDU.md` : méthode, calculs, résultats et interprétation.
- `resultats/` : mesures et illustrations produites par l'exécution.

L'énoncé désigne les calculs de gradients comme un SIFT simplifié : ce projet ne prétend pas implémenter le détecteur multi-échelle ni le descripteur SIFT complet.
