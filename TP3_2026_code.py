# TP3 2026 — Code compagnon de l'énoncé
# Copiez ou exécutez les blocs dans l'ordre, dans la même session.
# Complétez la ligne du trait gris à l'exercice 1.
# Pour MNIST, le backend PyTorch doit etre choisi avant le premier import de Keras.


# %% 1.2 — Créer l'image
import numpy as np

# Création d'une image 
image = np.zeros((8, 8))
image[1, 1] = 1          # Point blanc : ligne 2, colonne 2
image[4:6, 4:6] = 0.5    # Carre gris : lignes et colonnes 5 et 6

# %% 1.2 — Calculer les deux poolings
from skimage.measure import block_reduce

maximum = block_reduce(image, (2, 2), np.max)
moyenne = block_reduce(image, (2, 2), np.mean)

# %% 1.2 — Afficher les trois images
import matplotlib.pyplot as plt

def afficher_comparaison(image, maximum, moyenne):
    figure, axes = plt.subplots(1, 3, figsize=(8, 3))
    titres = ("Image initiale", "Max-pooling", "Pooling moyen")
    for axe, grille, titre in zip(axes, (image, maximum, moyenne), titres):
        axe.imshow(grille, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axe.set_title(titre)
        axe.set_axis_off()
    plt.show()

afficher_comparaison(image, maximum, moyenne)

# %% Exercice 1 — Préserver un détail
image = np.zeros((8, 8))
image[1, 1] = 1
# Ajoutez ici le trait gris en suivant les indices de l'enonce.
maximum = block_reduce(image, (2, 2), np.max)
moyenne = block_reduce(image, (2, 2), np.mean)
afficher_comparaison(image, maximum, moyenne)
print(maximum[1, 2], moyenne[1, 2])

# %% Exercice 2 — Le rôle du retournement
import numpy as np
from scipy import signal

A = np.array([[2, 0, -1], [2, 1, 2], [1, 0, 3]])
M = np.array([[0, 0, 1], [2, 0, -1], [1, 2, 1]])
# Convolution : SciPy retourne le noyau M de 180 degres.
convolution = signal.convolve2d(A, M, mode="same")
# Correlation : SciPy applique M dans son orientation initiale.
correlation = signal.correlate2d(A, M, mode="same")
print(convolution[1, 1], convolution[0, 0], correlation[1, 1])

# %% 2.3 — Préparer les fonctions et le filtre
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

def filtrer(image, noyau):
    # Garder la taille de la sortie et ajouter des zeros au bord.
    return signal.convolve2d(image, noyau, mode="same",
                             boundary="fill", fillvalue=0)

def comparer(image, resultat, palette="gray", minimum=0, maximum=1):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    # Afficher l'image d'origine entre 0 et 1.
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1,
                   interpolation="nearest")
    # Afficher la reponse du filtre avec les limites choisies.
    carte = axes[1].imshow(resultat, cmap=palette,
                           vmin=minimum, vmax=maximum,
                           interpolation="nearest")
    axes[0].set_title("Image initiale")
    axes[1].set_title("Image filtree")
    for axe in axes:
        axe.set_axis_off()
    fig.colorbar(carte, ax=axes[1])  # Echelle des reponses
    plt.show()

M1 = np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]])

# %% 2.3 — Charger le 7 de MNIST
import os

# Choisir le backend avant le premier import de Keras.
os.environ["KERAS_BACKEND"] = "torch"

from keras.datasets import mnist

jeu_apprentissage, (images_test, etiquettes_test) = mnist.load_data()
image = images_test[636].astype(float) / 255  # Intensites entre 0 et 1

# %% 2.3 — Afficher la réponse du filtre
reponse = filtrer(image, M1)
comparer(image, reponse, palette="RdBu_r", minimum=-6, maximum=6)

# %% Exercice 3 — Créer l'image des deux traits
traits = np.zeros((15, 15))
traits[2:9, 3] = 1    # Trait vertical, milieu en (5, 3)
traits[11, 6:13] = 1  # Trait horizontal, milieu en (11, 9)

# %% Exercice 3 — Vérifier les résultats avec M1
reponse = filtrer(traits, M1)
for ligne, colonne in [(5, 3), (11, 9), (5, 9)]:
    print((ligne, colonne), reponse[ligne, colonne])
comparer(traits, reponse, palette="RdBu_r", minimum=-6, maximum=6)

# %% Exercice 3 — Vérifier l'effet de M2
# Les lignes de M1 deviennent les colonnes de M2.
M2 = M1.T
reponse = filtrer(traits, M2)
comparer(traits, reponse, palette="RdBu_r", minimum=-6, maximum=6)

# %% Exercice 4 — Créer l'image et le filtre moyenneur
image = np.zeros((10, 10))
image[2:6, 2:6] = 0.5
image[7, 7] = 1
moyenneur = np.ones((3, 3)) / 9

# %% Exercice 4 — Vérifier les résultats
resultat = filtrer(image, moyenneur)
for ligne, colonne in [(3, 3), (2, 3), (7, 7)]:
    print((ligne, colonne), round(resultat[ligne, colonne], 3))
comparer(image, resultat)
