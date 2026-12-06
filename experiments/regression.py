import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nn_scratch.core import (calcule_cout_mse, passe_avant, passe_arriere,
                             sigmoide, lineaire, relu, tanh)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"



def pre_traitement(nom_fichier, seed, delimiteur=',', prop_val=0.2, prop_test=0.2):
    # Lecture du fichier contenant les données
    data = np.loadtxt(nom_fichier, delimiter=delimiteur)
    
    N = data.shape[0]           # nombre d'éléments
    nb_var = data.shape[1] - 1  # nombre de variables prédictives
    nb_cible = 1                # nombre de variables cibles
    x = data[:, :nb_var]        # matrice des données de dimension [N, nb_var]
    d = data[:, nb_var:]        # matrice contenant les valeurs de la variable cible de dimension [N, nb_cible]
 


    # Normalisation des données par un centrage-réduction des variables prédictives
    mu = x.mean(axis=0)
    sigma = x.std(axis=0)
    x = (x-mu)/sigma
    
    dmax = d.max()
    d = d / dmax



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

    return nb_var, nb_cible, dmax, x_app, d_app, x_val, d_val, x_test, d_test






# Shared building blocks (costs, forward/backward pass, activations) live in nn_scratch/core.py






def regression(D_c, activation, x_app, d_app, x_val, d_val, x_test, d_test, alpha=0.005, nb_iters=1000, taille_lot=None, init="uniforme"):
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

            # Passe avant 
            a, h = passe_avant(x_app[:, lot], W, b, activation)
            y_lot = h[-1]

            # Passe arrière : rétropropagation 
            delta_h = (y_lot-d_app[:, lot]) # Pour la dernière couche 
            delta_W, delta_b = passe_arriere(delta_h, a, h, W, activation)

            # Mise à jour des poids et des biais  
            for i in range(len(b)-1,-1,-1):
                b[i] -= alpha * delta_b[i]
                W[i] -= alpha * delta_W[i]



        # Calcul de la fonction perte de type MSE 
        a, h = passe_avant(x_app, W, b, activation)
        couts_apprentissage[t] = calcule_cout_mse(h[-1],d_app)

        a, h = passe_avant(x_val, W, b, activation)
        couts_validation[t] = calcule_cout_mse(h[-1],d_val)

        
    
    # Evaluation sur l'ensemble de test
    a, h = passe_avant(x_test, W, b, activation)
    y_test = h[-1] 
    cout_test = calcule_cout_mse(y_test,d_test)
    
    return couts_apprentissage[-1], couts_validation[-1], cout_test, couts_apprentissage, couts_validation





# Dataset: pass a file name from data/ as first argument (default: food_truck.txt)
nom_fichier = str(DATA_DIR / (sys.argv[1] if len(sys.argv) > 1 else "food_truck.txt"))

configurations = [
    ("Référence (régression linéaire)", [],      [lineaire]),
    ("Réseau 5-10",                     [5, 10], [relu, sigmoide, lineaire]),
]

for nom, couches_cachees, activation in configurations:
    rmse_test = []
    R2_test = []

    for seed in range(10):
        nb_var, nb_cible, dmax, x_app, d_app, x_val, d_val, x_test, d_test = pre_traitement(nom_fichier, seed)
        D_c = [nb_var] + couches_cachees + [nb_cible]
        cout_app, cout_val, cout_test, couts_apprentissage, couts_validation = regression(D_c, activation, x_app, d_app, x_val, d_val, x_test, d_test)

        rmse_test.append(dmax * np.sqrt(cout_test))   # en unités du fichier

    print(nom)
    print("RMSE moyenne sur l'ensemble de test : ", np.mean(rmse_test), "+/-", np.std(rmse_test))
    print("\n\n\n")



# Comparaison des stratégies de descente du gradient (même réseau, même seed)
strategies = [
    ("Par lot",      None),
    ("Mini-lots 16", 16),
    ("Stochastique", 1),
]

plt.figure(2)
plt.title("Influence de la stratégie de descente du gradient")

for nom, taille_lot in strategies:
    nb_var, nb_cible, dmax, x_app, d_app, x_val, d_val, x_test, d_test = pre_traitement(nom_fichier, 0)
    cout_app, cout_val, cout_test, couts_apprentissage, couts_validation = regression([nb_var, 5, 10, nb_cible], [relu, sigmoide, lineaire], x_app, d_app, x_val, d_val, x_test, d_test, nb_iters=200, taille_lot=taille_lot)
    print(nom, ": coût final d'apprentissage =", cout_app, ", coût de test =", cout_test)
    plt.plot(np.arange(couts_apprentissage.size), couts_apprentissage, label=nom)

plt.legend(loc="upper right")
plt.xlabel("Nombre d'époques")
plt.ylabel("Coût d'apprentissage")
plt.yscale("log")
plt.show()







### Expériences ###

np.seterr(over="ignore", invalid="ignore")  # un alpha trop grand peut faire diverger l'apprentissage

def evaluation(couches_cachees, activation, alpha=0.005, nb_iters=1000, taille_lot=None, init="uniforme", nb_seeds=10):
    # Apprend le réseau sur nb_seeds découpages/initialisations différents et renvoie :
    # les RMSE de test (en unités du fichier) et les courbes de coût moyen (apprentissage et validation)
    rmse = []
    apprentissage = []
    validation = []

    for seed in range(nb_seeds):
        nb_var, nb_cible, dmax, x_app, d_app, x_val, d_val, x_test, d_test = pre_traitement(nom_fichier, seed)
        D_c = [nb_var] + couches_cachees + [nb_cible]
        cout_app, cout_val, cout_test, couts_apprentissage, couts_validation = regression(D_c, activation, x_app, d_app, x_val, d_val, x_test, d_test, alpha=alpha, nb_iters=nb_iters, taille_lot=taille_lot, init=init)

        if np.isfinite(cout_test):
            rmse.append(dmax * np.sqrt(cout_test))
        else:
            rmse.append(np.nan)  # l'apprentissage a divergé
        apprentissage.append(couts_apprentissage)
        validation.append(couts_validation)

    return np.array(rmse), np.mean(apprentissage, axis=0), np.mean(validation, axis=0)



def trace_barres(numero, titre, noms, resultats):
    # Diagramme en barres : RMSE de test moyenne avec écart-type pour chaque variante
    # Les seeds pour lesquelles l'apprentissage a divergé (nan) sont exclues, barre vide si toutes ont divergé
    moyennes = [np.mean(r[~np.isnan(r)]) if np.any(~np.isnan(r)) else 0 for r in resultats]
    ecarts = [np.std(r[~np.isnan(r)]) if np.any(~np.isnan(r)) else 0 for r in resultats]

    plt.figure(numero)
    plt.title(titre)
    plt.bar(np.arange(len(noms)), moyennes, yerr=ecarts, capsize=5)
    plt.xticks(np.arange(len(noms)), noms, rotation=20)
    plt.ylabel("RMSE de test (moyenne sur 10 seeds)")
    plt.tight_layout()

    print(titre)
    for nom, m, e, r in zip(noms, moyennes, ecarts, resultats):
        nb_divergences = np.sum(np.isnan(r))
        if nb_divergences == len(r):
            print(nom, ": l'apprentissage diverge pour toutes les seeds")
        elif nb_divergences > 0:
            print(nom, ": RMSE =", round(m, 4), "+/-", round(e, 4), "(" + str(nb_divergences) + " divergence(s))")
        else:
            print(nom, ": RMSE =", round(m, 4), "+/-", round(e, 4))
    print("\n")



# Expérience 1 : influence du taux d'apprentissage alpha
alphas = [0.0005, 0.001, 0.005, 0.01, 0.02, 0.05]
resultats = []

plt.figure(3)
plt.title("Influence de alpha sur le coût d'apprentissage (réseau 5-10)")

cout_min = np.inf

for alpha in alphas:
    rmse, apprentissage, validation = evaluation([5, 10], [relu, sigmoide, lineaire], alpha=alpha)
    resultats.append(rmse)
    plt.plot(np.arange(1, apprentissage.size+1), apprentissage, label="alpha = " + str(alpha))
    if alpha == alphas[0]:
        cout_initial = apprentissage[0]
    if np.all(np.isfinite(apprentissage)):
        cout_min = min(cout_min, apprentissage.min())

plt.xscale("log")  # échelle log en abscisse pour bien voir la vitesse de convergence au début
plt.yscale("log")
plt.ylim(0.8 * cout_min, 2 * cout_initial)  # les courbes qui divergent sortent du cadre sinon
plt.legend(loc="upper right")
plt.xlabel("Nombre d'époques (échelle log)")
plt.ylabel("Coût d'apprentissage moyen")

trace_barres(4, "Influence de alpha", ["alpha = " + str(alpha) for alpha in alphas], resultats)



# Expérience 2 : influence du nombre d'itérations 
rmse, apprentissage, validation = evaluation([5, 10], [relu, sigmoide, lineaire], nb_iters=5000)

plt.figure(5)
plt.title("Coûts d'apprentissage et de validation sur 5000 époques (réseau 5-10)")
plt.plot(np.arange(apprentissage.size), apprentissage, label="Apprentissage")
plt.plot(np.arange(validation.size), validation, label="Validation")
plt.axvline(np.argmin(validation), color="gray", linestyle="--", label="Minimum de validation")
plt.legend(loc="upper right")
plt.xlabel("Nombre d'époques")
plt.ylabel("Coût moyen")
plt.yscale("log")
print("Nombre d'époques : minimum du coût de validation atteint à l'époque", np.argmin(validation), "\n\n")



# Expérience 3 : influence du nombre de couches cachées (10 neurones par couche, relu) 
architectures = [[], [10], [10, 10], [10, 10, 10]]
noms = ["0 couche", "1 couche", "2 couches", "3 couches"]
resultats = []

for couches_cachees in architectures:
    rmse, apprentissage, validation = evaluation(couches_cachees, [relu] * len(couches_cachees) + [lineaire])
    resultats.append(rmse)

trace_barres(6, "Influence du nombre de couches cachées", noms, resultats)



# Expérience 4 : influence du nombre de neurones (1 couche cachée, relu) 
neurones = [1, 2, 5, 10, 50]
resultats = []

for n in neurones:
    rmse, apprentissage, validation = evaluation([n], [relu, lineaire])
    resultats.append(rmse)

trace_barres(7, "Influence du nombre de neurones (1 couche cachée)", [str(n) + " neurones" for n in neurones], resultats)



# Expérience 5 : influence de la fonction d'activation (1 couche cachée de 10 neurones) 
activations = [relu, sigmoide, tanh, lineaire]
noms = ["relu", "sigmoide", "tanh", "lineaire"]
resultats = []

plt.figure(8)
plt.title("Influence de la fonction d'activation sur le coût d'apprentissage")

for fonction, nom in zip(activations, noms):
    rmse, apprentissage, validation = evaluation([10], [fonction, lineaire])
    resultats.append(rmse)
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
    rmse, apprentissage, validation = evaluation([10, 10], [relu, relu, lineaire], init=init)
    resultats.append(rmse)
    plt.plot(np.arange(apprentissage.size), apprentissage, label=init)

plt.legend(loc="upper right")
plt.xlabel("Nombre d'époques")
plt.ylabel("Coût d'apprentissage moyen")
plt.yscale("log")

trace_barres(11, "Influence de l'initialisation des poids", inits, resultats)



plt.show()