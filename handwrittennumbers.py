"""
Classification de chiffres manuscrits avec scikit-learn
Dataset: Digits (images 8x8 de chiffres écrits à la main)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def afficher_chiffres(images, labels, exemples, figsize=(10, 10)):
    """
    Affiche une grille de chiffres manuscrits avec leurs labels.
    
    Args:
        images: Array contenant les images
        labels: Array contenant les labels
        exemples: Liste des indices à afficher
        figsize: Taille de la figure
    """
    n_exemples = len(exemples)
    n_lignes = int(np.ceil(np.sqrt(n_exemples)))
    
    fig, axes = plt.subplots(n_lignes, n_lignes, figsize=figsize)
    axes = axes.flatten()
    
    for i, idx in enumerate(exemples):
        axes[i].imshow(images[idx], cmap='binary')
        axes[i].set_title(f'Chiffre: {labels[idx]}')
        axes[i].axis('off')
    
    for i in range(n_exemples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    return fig


def main():
    # Chargement du dataset
    digits = datasets.load_digits()
    X, y = digits.data, digits.target
    
    # Affichage d'exemples
    print("=== Visualisation des données ===")
    afficher_chiffres(digits.images, y, range(16))
    plt.show()
    
    # Caractéristiques du dataset
    print("\n=== Caractéristiques du dataset ===")
    print(f"Nombre total d'images: {len(digits.images)}")
    print(f"Taille de chaque image: {digits.images.shape[1]}x{digits.images.shape[2]} pixels")
    print(f"Nombre de features: {X.shape[1]}")
    print(f"Classes: {np.unique(y)}")
    
    # Exemple détaillé
    print("\n=== Exemple détaillé (première image) ===")
    print("Valeurs des pixels (0=blanc, 16=noir):")
    print(digits.images[0])
    print(f"Label: {y[0]}")
    
    # Séparation train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n=== Répartition des données ===")
    print(f"Entraînement: {len(X_train)} images")
    print(f"Test: {len(X_test)} images")
    
    # Entraînement du modèle
    print("\n=== Entraînement du modèle ===")
    model = MLPClassifier(
        hidden_layer_sizes=(15,),
        max_iter=200,
        random_state=42,
        verbose=False
    )
    model.fit(X_train, y_train)
    
    # Évaluation
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    print(f"\n=== Résultats ===")
    print(f"Précision sur l'entraînement: {train_score:.2%}")
    print(f"Précision sur le test: {test_score:.2%}")


if __name__ == "__main__":
    main()