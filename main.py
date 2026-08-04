"""
==========================================================
Projet : Détection des maladies des feuilles de riz
Auteur : Denis Nantenaina
Université : EMIT - Université de Fianarantsoa
==========================================================

Point d'entrée principal du projet.

Menu :
1. Prétraitement
2. Construction du modèle
3. Entraînement
4. Évaluation
5. Prédiction
"""

import os


def menu():

    while True:

        print("\n===================================")
        print(" Détection des maladies du riz")
        print("===================================")
        print("1 - Prétraitement")
        print("2 - Construire le modèle")
        print("3 - Entraîner le modèle")
        print("4 - Évaluer le modèle")
        print("5 - Prédire une image")
        print("0 - Quitter")
        print("===================================")

        choix = input("Votre choix : ")

        if choix == "1":
            os.system("python src/preprocess.py")

        elif choix == "2":
            os.system("python src/model.py")

        elif choix == "3":
            os.system("python src/train.py")

        elif choix == "4":
            os.system("python src/evaluate.py")

        elif choix == "5":
            os.system("python src/predict.py")

        elif choix == "0":
            print("\nAu revoir.")
            break

        else:
            print("Choix invalide.")


if __name__ == "__main__":
    menu()