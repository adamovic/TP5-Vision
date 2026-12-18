"""Comparaison reproductible d'histogrammes LBP et de pixels bruts."""

from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from skimage.feature import local_binary_pattern


def extraire_descripteur_lbp(image, P=8, R=1):
    image = np.asarray(image)
    # Digits est entier (0..16), même si load_digits fournit des flottants.
    if not np.issubdtype(image.dtype, np.integer):
        if not np.all(np.isfinite(image)) or not np.all(image == np.floor(image)):
            raise ValueError("L'image doit contenir des niveaux de gris entiers.")
        image = image.astype(np.int64)
    lbp = local_binary_pattern(image, P=P, R=R, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=P + 2, range=(0, P + 2))
    if not hist.sum():
        raise ValueError("L'image ne doit pas être vide.")
    return hist.astype(float) / hist.sum()


def experimenter(dossier='resultats'):
    output = Path(dossier)
    output.mkdir(parents=True, exist_ok=True)
    digits = load_digits()
    images, labels = digits.images, digits.target
    indices = np.arange(len(labels))
    train, test = train_test_split(indices, test_size=0.2, random_state=42, stratify=labels)
    lbp = np.array([extraire_descripteur_lbp(image) for image in images])
    pixels = images.reshape(len(images), -1)
    resultats = {'echantillons': len(labels), 'apprentissage': len(train), 'test': len(test),
                 'graine': 42, 'modeles': {}}
    predictions = {}
    matrices = {}
    for nom, caracteristiques in [('lbp', lbp), ('pixels', pixels)]:
        modele = SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42)
        modele.fit(caracteristiques[train], labels[train])
        prediction = modele.predict(caracteristiques[test])
        cm = confusion_matrix(labels[test], prediction, labels=np.arange(10))
        erreurs = cm.sum(axis=1) - np.diag(cm)
        resultats['modeles'][nom] = {
            'caracteristiques': caracteristiques.shape[1],
            'exactitude': float(accuracy_score(labels[test], prediction)),
            'erreurs_par_classe': erreurs.tolist(),
            'classes_plus_confondues': np.flatnonzero(erreurs == erreurs.max()).tolist(),
            'matrice_confusion': cm.tolist(),
            'rapport': classification_report(labels[test], prediction, output_dict=True, zero_division=0),
        }
        predictions[nom], matrices[nom] = prediction, cm

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, nom, titre in zip(axes, ('lbp', 'pixels'), ('LBP uniforme + SVM', 'Pixels bruts + SVM')):
        cm = matrices[nom]
        im = ax.imshow(cm, cmap='Greens', vmin=0, vmax=cm.max())
        ax.set(title=titre, xlabel='Classe prédite', ylabel='Classe réelle', xticks=range(10), yticks=range(10))
        for row in range(10):
            for col in range(10):
                ax.text(col, row, str(cm[row, col]), ha='center', va='center',
                        color='white' if cm[row, col] > cm.max() / 2 else 'black', fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(output / 'matrices_confusion.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5), constrained_layout=True)
    for ax, index in zip(axes.flat, range(10)):
        ax.imshow(images[test[index]], cmap='gray', vmin=0, vmax=16)
        ax.set_title(f"Réel {labels[test[index]]} | LBP {predictions['lbp'][index]}\nPixels {predictions['pixels'][index]}", fontsize=9)
        ax.axis('off')
    fig.savefig(output / 'exemples_predictions.png', dpi=160)
    plt.close(fig)
    (output / 'mesures.json').write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding='utf-8')
    return resultats
