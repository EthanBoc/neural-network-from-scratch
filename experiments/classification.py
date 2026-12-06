import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nn_scratch.core import (calcule_cout, passe_avant, passe_arriere,
                             sigmoide, softmax, relu, tanh)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"



def pre_traitement(nom_fichier, seed, delimiteur=',', prop_val=0.2, prop_test=0.2):
    # Lecture du fichier contenant les données
    data = np.loadtxt(nom_fichier, delimiter=delimiteur)
    
    N = data.shape[0]                    # nombre d'éléments
    nb_var = data.shape[1] - 1           # nombre de variables prédictives
    nb_cible = int(data[:,-1].max()) + 1 # nombre de variables cibles
    x = data[:, :nb_var]                 # matrice des données de dimension [N, nb_var]
    d = np.zeros((N,nb_cible))           # matrice contenant les valeurs de la variable cible de dimension [N, nb_cible]
    for i in range(N):
        classe = int(data[i][-1])
        d[i][classe] = 1
 


    # Normalisation des données par un centrage-réduction des variables prédictives
    mu = x.mean(axis=0)
    sigma = x.std(axis=0)
    x = (x-mu)/sigma



    # Découpage des données initiales en trois sous-ensembles distincts d'apprentissage, de validation et de test
    N_val = int(N * prop_val)
    N_test = int(N * prop_test)
    N_app = N - N_val - N_test
    np.random.seed(seed) # fixé pour pouvoir reproduire les mêmes configurations
    indices = np.random.permutation(N)
    indices_val = indices[: N_val]
    indices_test = indices[N_val : N_val+N_test]
    indices_app = indices[N_val+N_test :]

    x_app = x[indices_app]
    d_app = d[indices_app]

    x_val = x[indices_val]
    d_val = d[indices_val]

    x_test = x[indices_test]
    d_test = d[indices_test]

    return nb_var, nb_cible, x_app, d_app, x_val, d_val, x_test, d_test






# Shared building blocks (costs, forward/backward pass, activations) live in nn_scratch/core.py






def classification(D_c, activation, x_app, d_app, x_val, d_val, x_test, d_test, alpha=0.005, nb_iters=1000, taille_lot=None, init="uniforme", renvoyer_reseau=False):
    couts_apprentissage = np.zeros(nb_iters)
    couts_validation = np.zeros(nb_iters)



    # Initialisation aléatoire des poids et du réseau
    W = []
    b = []
    
    for i in range(len(D_c)-1):    
        if init == "uniforme":   # uniforme sur [-1, 1]
            W.append(2 * np.random.random((D_c[i+1], D_c[i])) - 1)
        elif init == "petits":   # uniforme sur [-0.01, 0.01]
            W.append(0.01 * (2 * np.random.random((D_c[i+1], D_c[i])) - 1))
        elif init == "xavier":   # gaussienne d'écart-type sqrt(1/n_entrée), adaptée à sigmoide/tanh
            W.append(np.random.randn(D_c[i+1], D_c[i]) * np.sqrt(1 / D_c[i]))
        elif init == "he":       # gaussienne d'écart-type sqrt(2/n_entrée), adaptée à relu
            W.append(np.random.randn(D_c[i+1], D_c[i]) * np.sqrt(2 / D_c[i]))
        else:
            raise ValueError("Initialisation inconnue. Choisir entre 'uniforme', 'petits', 'xavier' et 'he'.")
        b.append(np.zeros((D_c[i+1],1)))



    # Les données sont présentées en entrée du réseau comme des vecteurs colonnes
    x_app = x_app.T
    d_app = d_app.T 

    x_val = x_val.T 
    d_val = d_val.T 

    x_test = x_test.T 
    d_test = d_test.T 



    # Choix de la stratégie de descente du gradient
    N_app = x_app.shape[1]
    if taille_lot is None:
        taille_lot = N_app  # descente par lot : un seul lot contenant toutes les données
    # taille_lot = 1 : descente stochastique, 1 < taille_lot < N_app : descente par mini-lots



    for t in range(nb_iters): 
        indices = np.random.permutation(N_app)

        for debut in range(0, N_app, taille_lot):
            lot = indices[debut : debut+taille_lot]

            # Passe avant sur le lot (les éléments sont les colonnes de x_app)
            a, h = passe_avant(x_app[:, lot], W, b, activation)
            y_lot = h[-1]

            # Passe arrière : rétropropagation sur le lot
            delta_h = (y_lot-d_app[:, lot]) # Pour la dernière couche 
            delta_W, delta_b = passe_arriere(delta_h, a, h, W, activation)

            # Mise à jour des poids et des biais  
            for i in range(len(b)-1,-1,-1):
                b[i] -= alpha * delta_b[i]
                W[i] -= alpha * delta_W[i]



        # Calcul de la fonction perte de type entropie croisée sur les ensembles complets, à la fin de l'époque
        a, h = passe_avant(x_app, W, b, activation)
        couts_apprentissage[t] = calcule_cout(h[-1],d_app)

        a, h = passe_avant(x_val, W, b, activation)
        couts_validation[t] = calcule_cout(h[-1],d_val)

        
    
    # Evaluation sur l'ensemble de test
    a, h = passe_avant(x_test, W, b, activation)
    y_test = h[-1] 
    cout_test = calcule_cout(y_test,d_test)
    
    if renvoyer_reseau:  # utile pour réutiliser le réseau appris (tracé de la frontière de décision)
        return y_test, couts_apprentissage[-1], couts_validation[-1], cout_test, couts_apprentissage, couts_validation, W, b
    return y_test, couts_apprentissage[-1], couts_validation[-1], cout_test, couts_apprentissage, couts_validation





# Dataset: pass a file name from data/ as first argument (default: scores.txt)
nom_fichier = str(DATA_DIR / (sys.argv[1] if len(sys.argv) > 1 else "scores.txt"))

configurations = [
    ("Référence (régression logistique)", [],      [softmax]),
    ("Réseau 5-10",                       [5, 10], [relu, sigmoide, softmax]),
]

for nom, couches_cachees, activation in configurations:
    taux_classification = []
    rappel = []
    precision = []
    f_mesure = []
    auc = []
    matrice_confusion = 0

    for seed in range(10):
        nb_var, nb_cible, x_app, d_app, x_val, d_val, x_test, d_test = pre_traitement(nom_fichier, seed)
        D_c = [nb_var] + couches_cachees + [nb_cible]
        y_test, cout_app, cout_val, cout_test, couts_apprentissage, couts_validation = classification(D_c, activation, x_app, d_app, x_val, d_val, x_test, d_test)

        # Passage des probabilités à une classe : on garde la plus probable
        classe_pred = np.argmax(y_test, axis=0)   # y_test : [nb_cible, N_test] -> max sur chaque colonne
        classe_vraie = np.argmax(d_test, axis=1)  # d_test : [N_test, nb_cible] -> position du 1 sur chaque ligne

        taux_classification.append(np.mean(classe_pred == classe_vraie))

        # Matrice de confusion : M[i, j] = nombre d'éléments de vraie classe i prédits en classe j
        M = np.zeros((nb_cible, nb_cible), dtype=int)
        for v, p in zip(classe_vraie, classe_pred):
            M[v, p] += 1
        matrice_confusion = matrice_confusion + M  # cumulée sur les 10 seeds

        # Rappel (sur les lignes) et précision (sur les colonnes) pour chaque classe
        r = np.diag(M) / np.maximum(np.sum(M, axis=1), 1)
        p = np.diag(M) / np.maximum(np.sum(M, axis=0), 1)  # max(.,1) : évite 0/0 si une classe n'est jamais prédite
        rappel.append(r)
        precision.append(p)
        f_mesure.append(2 * r * p / np.maximum(r + p, 1e-12))

        # Courbe ROC (seulement pour un problème binaire) : score = probabilité de la classe 1
        if nb_cible == 2:
            p1 = y_test[1, :]
            s = np.linspace(0, 1, 101)
            vp = np.zeros(101)
            vn = np.zeros(101)
            fp = np.zeros(101)
            fn = np.zeros(101)

            for i in range(101):
                vp[i] = np.sum((classe_vraie == 1) & (p1 >= s[i]))
                vn[i] = np.sum((classe_vraie == 0) & (p1 < s[i]))
                fp[i] = np.sum((classe_vraie == 0) & (p1 >= s[i]))
                fn[i] = np.sum((classe_vraie == 1) & (p1 < s[i]))

            taux_vp = vp / (vp + fn)
            taux_fp = fp / (fp + vn)

            plt.figure(1)
            plt.plot(taux_fp, taux_vp, label=nom + " " + str(seed))

    print(nom)
    print("Taux de classification moyen : ", np.mean(taux_classification), "+/-", np.std(taux_classification))
    print("Rappel moyen par classe : ", np.mean(rappel, axis=0))
    print("Précision moyenne par classe : ", np.mean(precision, axis=0))
    print("F-mesure moyenne par classe : ", np.mean(f_mesure, axis=0))
    print("Matrice de confusion (cumulée sur les 10 seeds) :")
    print(matrice_confusion)

    print("\n\n\n")

if nb_cible == 2:
    plt.figure(1)
    plt.title("Courbe ROC")
    plt.legend(loc="lower right", fontsize="small")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.show()







### Expériences ###

np.seterr(over="ignore", invalid="ignore")  # un alpha trop grand peut faire diverger l'apprentissage



def evaluation(couches_cachees, activation, alpha=0.005, nb_iters=1000, taille_lot=None, init="uniforme", nb_seeds=10):
    # Apprend le réseau sur nb_seeds découpages/initialisations différents et renvoie :
    # les taux de classification de test et les courbes de coût moyen (apprentissage et validation)
    taux = []
    apprentissage = []
    validation = []

    for seed in range(nb_seeds):
        nb_var, nb_cible, x_app, d_app, x_val, d_val, x_test, d_test = pre_traitement(nom_fichier, seed)
        D_c = [nb_var] + couches_cachees + [nb_cible]
        y_test, cout_app, cout_val, cout_test, couts_apprentissage, couts_validation = classification(D_c, activation, x_app, d_app, x_val, d_val, x_test, d_test, alpha=alpha, nb_iters=nb_iters, taille_lot=taille_lot, init=init)

        if np.all(np.isfinite(y_test)):
            taux.append(np.mean(np.argmax(y_test, axis=0) == np.argmax(d_test, axis=1)))
        else:
            taux.append(np.nan)  # l'apprentissage a divergé
        apprentissage.append(couts_apprentissage)
        validation.append(couts_validation)

    return np.array(taux), np.mean(apprentissage, axis=0), np.mean(validation, axis=0)



def trace_barres(numero, titre, noms, resultats):
    # Diagramme en barres : taux de classification de test moyen avec écart-type pour chaque variante
    # Les seeds pour lesquelles l'apprentissage a divergé (nan) sont exclues ; barre vide si toutes ont divergé
    moyennes = [np.mean(r[~np.isnan(r)]) if np.any(~np.isnan(r)) else 0 for r in resultats]
    ecarts = [np.std(r[~np.isnan(r)]) if np.any(~np.isnan(r)) else 0 for r in resultats]

    plt.figure(numero)
    plt.title(titre)
    plt.bar(np.arange(len(noms)), moyennes, yerr=ecarts, capsize=5)
    plt.xticks(np.arange(len(noms)), noms, rotation=20)
    plt.ylim(max(0, min(moyennes) - 0.15), 1.02)  # zoom sur la zone utile
    plt.ylabel("Taux de classification de test (moyenne sur 10 seeds)")
    plt.tight_layout()

    print(titre)
    for nom, m, e, r in zip(noms, moyennes, ecarts, resultats):
        nb_divergences = np.sum(np.isnan(r))
        if nb_divergences == len(r):
            print(nom, ": l'apprentissage diverge pour toutes les seeds")
        elif nb_divergences > 0:
            print(nom, ": taux =", round(m, 4), "+/-", round(e, 4), "(" + str(nb_divergences) + " divergence(s))")
        else:
            print(nom, ": taux =", round(m, 4), "+/-", round(e, 4))
    print("\n")



# Expérience 1 : influence du taux d'apprentissage alpha 
alphas = [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
resultats = []
cout_min = np.inf

plt.figure(3)
plt.title("Influence de alpha sur le coût d'apprentissage (réseau 5-10)")

for alpha in alphas:
    taux, apprentissage, validation = evaluation([5, 10], [relu, sigmoide, softmax], alpha=alpha)
    resultats.append(taux)
    plt.plot(np.arange(1, apprentissage.size+1), apprentissage, label="alpha = " + str(alpha))
    if alpha == alphas[0]:
        cout_initial = apprentissage[0]
    if np.all(np.isfinite(apprentissage)):
        cout_min = min(cout_min, apprentissage.min())

plt.xscale("log")  # échelle log en abscisse pour bien voir la vitesse de convergence au début
plt.yscale("log")
plt.ylim(0.8 * cout_min, 2 * cout_initial)  # les courbes qui divergent sortent du cadre au lieu d'écraser l'échelle
plt.legend(loc="lower left")
plt.xlabel("Nombre d'époques (échelle log)")
plt.ylabel("Coût d'apprentissage moyen")

trace_barres(4, "Influence de alpha", ["alpha = " + str(alpha) for alpha in alphas], resultats)



# Expérience 2 : influence du nombre d'itérations
taux, apprentissage, validation = evaluation([5, 10], [relu, sigmoide, softmax], nb_iters=5000)

plt.figure(5)
plt.title("Coûts d'apprentissage et de validation sur 5000 époques (réseau 5-10)")
plt.plot(np.arange(apprentissage.size), apprentissage, label="Apprentissage")
plt.plot(np.arange(validation.size), validation, label="Validation")
plt.axvline(np.argmin(validation), color="gray", linestyle="--", label="Minimum de validation")
plt.legend(loc="upper right")
plt.xlabel("Nombre d'époques")
plt.ylabel("Coût moyen")
plt.yscale("log")
print("Nombre d'époques : minimum du coût de validation atteint à l'époque", np.argmin(validation))
print("Taux de classification après 5000 époques :", round(np.nanmean(taux), 4), "\n\n")



# Expérience 3 : influence du nombre de couches cachées (10 neurones par couche, relu)
architectures = [[], [10], [10, 10], [10, 10, 10]]
noms = ["0 couche", "1 couche", "2 couches", "3 couches"]
resultats = []

for couches_cachees in architectures:
    taux, apprentissage, validation = evaluation(couches_cachees, [relu] * len(couches_cachees) + [softmax])
    resultats.append(taux)

trace_barres(6, "Influence du nombre de couches cachées", noms, resultats)



# Expérience 4 : influence du nombre de neurones (1 couche cachée, relu) 
neurones = [1, 2, 5, 10, 50]
resultats = []

for n in neurones:
    taux, apprentissage, validation = evaluation([n], [relu, softmax])
    resultats.append(taux)

trace_barres(7, "Influence du nombre de neurones (1 couche cachée)", [str(n) + " neurones" for n in neurones], resultats)



# Expérience 5 : influence de la fonction d'activation (1 couche cachée de 10 neurones) 
activations = [relu, sigmoide, tanh]
noms = ["relu", "sigmoide", "tanh"]
resultats = []

plt.figure(8)
plt.title("Influence de la fonction d'activation sur le coût d'apprentissage")

for fonction, nom in zip(activations, noms):
    taux, apprentissage, validation = evaluation([10], [fonction, softmax])
    resultats.append(taux)
    plt.plot(np.arange(apprentissage.size), apprentissage, label=nom)

plt.legend(loc="upper right")
plt.xlabel("Nombre d'époques")
plt.ylabel("Coût d'apprentissage moyen")
plt.yscale("log")

trace_barres(9, "Influence de la fonction d'activation", noms, resultats)



# Expérience 6 : influence de l'initialisation des poids (réseau 10-10, relu)
inits = ["uniforme", "petits", "xavier", "he"]
resultats = []

plt.figure(10)
plt.title("Influence de l'initialisation des poids sur le coût d'apprentissage")

for init in inits:
    taux, apprentissage, validation = evaluation([10, 10], [relu, relu, softmax], init=init)
    resultats.append(taux)
    plt.plot(np.arange(apprentissage.size), apprentissage, label=init)

plt.legend(loc="upper right")
plt.xlabel("Nombre d'époques")
plt.ylabel("Coût d'apprentissage moyen")
plt.yscale("log")

trace_barres(11, "Influence de l'initialisation des poids", inits, resultats)



# Expérience 7 : frontière de décision (seulement avec deux variables prédictives) 
nb_var, nb_cible, x_app, d_app, x_val, d_val, x_test, d_test = pre_traitement(nom_fichier, 0)

if nb_var == 2:
    # Grille de points couvrant les données (centrées-réduites)
    x_tout = np.vstack((x_app, x_val, x_test))
    g1, g2 = np.meshgrid(np.linspace(x_tout[:, 0].min() - 0.5, x_tout[:, 0].max() + 0.5, 200),
                         np.linspace(x_tout[:, 1].min() - 0.5, x_tout[:, 1].max() + 0.5, 200))
    x_grille = np.vstack((g1.ravel(), g2.ravel()))  # [2, 40000] : chaque colonne est un point de la grille

    modeles = [
        ("Référence (régression logistique)", [nb_var, nb_cible],        [softmax]),
        ("Réseau 5-10",                       [nb_var, 5, 10, nb_cible], [relu, sigmoide, softmax]),
    ]

    for numero, (nom, D_c, activation) in enumerate(modeles):
        np.random.seed(0)
        y_test, cout_app, cout_val, cout_test, couts_apprentissage, couts_validation, W, b = classification(D_c, activation, x_app, d_app, x_val, d_val, x_test, d_test, renvoyer_reseau=True)

        # Classe prédite pour chaque point de la grille
        a, h = passe_avant(x_grille, W, b, activation)
        classe_grille = np.argmax(h[-1], axis=0).reshape(g1.shape)

        plt.figure(12 + numero)
        plt.title("Frontière de décision : " + nom)
        plt.contourf(g1, g2, classe_grille, alpha=0.3, cmap="coolwarm")
        classe_app = np.argmax(d_app, axis=1)
        classe_test = np.argmax(d_test, axis=1)
        plt.scatter(x_app[classe_app == 0, 0], x_app[classe_app == 0, 1], color="blue", marker="+", label="Apprentissage classe 0")
        plt.scatter(x_app[classe_app == 1, 0], x_app[classe_app == 1, 1], color="red", marker="+", label="Apprentissage classe 1")
        plt.scatter(x_test[classe_test == 0, 0], x_test[classe_test == 0, 1], color="blue", marker="o", edgecolors="black", label="Test classe 0")
        plt.scatter(x_test[classe_test == 1, 0], x_test[classe_test == 1, 1], color="red", marker="o", edgecolors="black", label="Test classe 1")
        plt.legend(loc="lower left", fontsize="small")
        plt.xlabel("Variable 1 (centrée-réduite)")
        plt.ylabel("Variable 2 (centrée-réduite)")

plt.show()
