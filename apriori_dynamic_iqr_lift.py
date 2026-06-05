# On importe defaultdict depuis le module collections
# defaultdict permet de créer un dictionnaire avec une valeur par défaut automatique
from collections import defaultdict

# On importe combinations depuis itertools
# Cette fonction permet de générer toutes les combinaisons possibles d'éléments
# Elle sera utilisée pour créer les règles d'association (A => B)
from itertools import combinations

# Imports supplémentaires pour les calculs, le temps et la sauvegarde
import time
import csv
import os
import numpy as np


# -------------------------------
# FONCTION 1 : Chargement des transactions
# -------------------------------
def load_transactions(filename):
    """Charge les données nettoyées et les transforme en liste de listes."""
    
    transactions = []
    
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            transactions.append(line.strip().split(','))
    
    return transactions


# -------------------------------
# FONCTION 2 : Calcul du support d’un itemset
# -------------------------------
def calculate_support(itemset, transactions):
    """
    Calcule le support réel d’un itemset :
    support = nombre de transactions contenant l’itemset / nombre total de transactions
    """
    count = 0
    
    for transaction in transactions:
        if itemset.issubset(set(transaction)):
            count += 1
    
    return count / len(transactions)


# -------------------------------
# FONCTION 3 : Trouver les itemsets fréquents de taille 1
# -------------------------------
def get_frequent_1_itemsets(transactions, min_support):
    """Trouve les éléments seuls (taille 1) qui respectent le support minimum."""
    
    counts = defaultdict(int)
    
    for transaction in transactions:
        for item in transaction:
            counts[frozenset([item])] += 1
    
    n = len(transactions)
    
    return {
        itemset: count / n
        for itemset, count in counts.items()
        if count / n >= min_support
    }


# -------------------------------
# FONCTION 4 : Génération des candidats
# -------------------------------
def generate_candidates(frequent_itemsets, k):
    """Génère les candidats de taille k en combinant les itemsets de taille k-1."""
    
    candidates = set()
    list_frequent = list(frequent_itemsets.keys())
    
    for i in range(len(list_frequent)):
        for j in range(i + 1, len(list_frequent)):
            union_set = list_frequent[i] | list_frequent[j]
            
            if len(union_set) == k:
                candidates.add(union_set)
    
    return candidates


# -------------------------------
# FONCTION 5 : Calcul du minsup dynamique (Median + IQR + Std)
# -------------------------------
def calculate_dynamic_minsup_iqr(support_values, coeff_iqr=0.3, coeff_std=0.05):
    """
    Calcule automatiquement un support minimum dynamique.

    FORMULE :
    minsup = median + coeff_iqr * IQR + coeff_std * std

    Où :
    - median = tendance centrale robuste
    - IQR = variabilité centrale des supports
    - std = dispersion globale

    Pourquoi c'est intéressant ?
    ----------------------------
    - Plus robuste qu'une simple moyenne
    - Plus adaptatif qu'un minsup fixe
    - Réduit l'effet des valeurs extrêmes
    """

    # Sécurité si la liste est vide
    if not support_values:
        return 0.01

    q1 = np.percentile(support_values, 25)
    q3 = np.percentile(support_values, 75)
    iqr = q3 - q1
    median = np.median(support_values)
    std = np.std(support_values)

    dynamic_minsup = median + coeff_iqr * iqr + coeff_std * std

    # On borne le minsup pour éviter des valeurs absurdes
    dynamic_minsup = max(0.01, min(0.9, dynamic_minsup))

    return dynamic_minsup


# -------------------------------
# FONCTION 6 : Calcul du lift
# -------------------------------
def calculate_lift(support_itemset, support_antecedent, support_consequent):
    """
    Formule du lift :

    lift(A => B) = confidence(A => B) / support(B)

    Ou encore :
    lift = support(A∪B) / (support(A) * support(B))

    Interprétation :
    - lift > 1  : relation positive intéressante
    - lift = 1  : indépendance
    - lift < 1  : relation peu utile
    """

    if support_antecedent == 0 or support_consequent == 0:
        return 0

    confidence = support_itemset / support_antecedent
    lift = confidence / support_consequent
    return lift


# -------------------------------
# FONCTION 7 : Algorithme Apriori amélioré
# -------------------------------
def run_apriori_dynamic_iqr_lift(transactions, min_confidence, min_lift=1.2):
    """
    Version améliorée de ton Apriori classique avec :

    1) minsup dynamique basé sur :
       - médiane
       - IQR
       - écart-type

    2) filtrage des règles par :
       - confiance
       - lift

    IMPORTANT :
    -----------
    Contrairement à ton Apriori classique,
    le support minimum n'est plus fixe.

    Il est recalculé dynamiquement à chaque niveau.
    """

    n = len(transactions)

    # Dictionnaire qui stockera TOUS les itemsets fréquents trouvés
    all_frequent_itemsets = {}

    # -------------------------------
    # ÉTAPE 1 : Calcul initial des supports des 1-itemsets
    # -------------------------------
    counts = defaultdict(int)

    for transaction in transactions:
        for item in transaction:
            counts[frozenset([item])] += 1

    supports_1 = [count / n for count in counts.values()]

    # Calcul du minsup dynamique initial
    min_support = calculate_dynamic_minsup_iqr(supports_1)

    print(f"\n🔹 Minsup dynamique initial calculé : {min_support:.4f}")

    # On récupère les 1-itemsets fréquents selon ce minsup
    current_frequent = {
        itemset: count / n
        for itemset, count in counts.items()
        if count / n >= min_support
    }

    all_frequent_itemsets.update(current_frequent)

    print(f"Taille 1 : {len(current_frequent)} itemsets fréquents trouvés.")

    # On commence ensuite avec les itemsets de taille 2
    k = 2

    # -------------------------------
    # BOUCLE PRINCIPALE APRIORI
    # -------------------------------
    while current_frequent:

        # Génération des candidats de taille k
        candidates = generate_candidates(current_frequent, k)

        # Si aucun candidat n'est généré, on arrête
        if not candidates:
            break

        current_counts = defaultdict(int)

        # -------------------------------
        # Comptage du support des candidats
        # -------------------------------
        for transaction in transactions:
            transaction_set = set(transaction)

            for cand in candidates:
                if cand.issubset(transaction_set):
                    current_counts[cand] += 1

        # Calcul des supports des candidats de ce niveau
        candidate_supports = [count / n for count in current_counts.values()]

        # Si aucun support calculé, on arrête
        if not candidate_supports:
            break

        # -------------------------------
        # 🔥 AMÉLIORATION PRINCIPALE :
        # recalcul du minsup à chaque niveau
        # -------------------------------
        min_support = calculate_dynamic_minsup_iqr(candidate_supports)

        print(f"\n🔹 Taille {k} : minsup dynamique recalculé = {min_support:.4f}")

        # Filtrage des fréquents selon le minsup dynamique
        current_frequent = {
            itemset: count / n
            for itemset, count in current_counts.items()
            if count / n >= min_support
        }

        if not current_frequent:
            break

        all_frequent_itemsets.update(current_frequent)

        print(f"Taille {k} : {len(current_frequent)} itemsets fréquents trouvés.")

        k += 1

    # -------------------------------
    # ÉTAPE 2 : Génération des règles d'association
    # -------------------------------
    rules = []

    for itemset, support_itemset in all_frequent_itemsets.items():

        # Une règle nécessite au moins 2 items
        if len(itemset) > 1:

            for i in range(1, len(itemset)):
                for antecedent in combinations(itemset, i):

                    antecedent = frozenset(antecedent)
                    consequent = itemset - antecedent

                    # Support de l’antécédent
                    support_antecedent = all_frequent_itemsets.get(
                        antecedent,
                        calculate_support(antecedent, transactions)
                    )

                    # Support du conséquent
                    support_consequent = all_frequent_itemsets.get(
                        consequent,
                        calculate_support(consequent, transactions)
                    )

                    if support_antecedent == 0 or support_consequent == 0:
                        continue

                    # Confiance
                    confidence = support_itemset / support_antecedent

                    # Lift
                    lift = calculate_lift(
                        support_itemset,
                        support_antecedent,
                        support_consequent
                    )

                    # -------------------------------
                    # 🔥 AMÉLIORATION :
                    # on garde la règle seulement si :
                    # - confiance suffisante
                    # - lift suffisant
                    # -------------------------------
                    if confidence >= min_confidence and lift >= min_lift:
                        rules.append((antecedent, consequent, support_itemset, confidence, lift))

    return all_frequent_itemsets, rules


# -------------------------------
# FONCTION 8 : Sauvegarde CSV (résumé)
# -------------------------------
def save_summary_results(version, dataset_name, min_confidence, min_lift,
                         n_transactions, nb_itemsets, nb_rules, execution_time,
                         output_csv="experiences/resultats_comparaison.csv"):
    """
    Sauvegarde une ligne de résumé dans un fichier CSV.
    Ce fichier servira plus tard pour faire les graphes.
    """

    os.makedirs("experiences", exist_ok=True)
    file_exists = os.path.isfile(output_csv)

    with open(output_csv, mode='a', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "version",
                "dataset",
                "min_confidence",
                "min_lift",
                "nb_transactions",
                "nb_itemsets",
                "nb_rules",
                "execution_time_sec"
            ])

        writer.writerow([
            version,
            dataset_name,
            min_confidence,
            min_lift,
            n_transactions,
            nb_itemsets,
            nb_rules,
            round(execution_time, 4)
        ])


# -------------------------------
# FONCTION 9 : Sauvegarde détaillée TXT
# -------------------------------
def save_detailed_results(version, itemsets, rules, min_confidence, min_lift,
                          execution_time, dataset_name):
    """
    Sauvegarde les résultats détaillés dans des fichiers texte.
    """

    folder = f"experiences/{version}"
    os.makedirs(folder, exist_ok=True)

    with open(f"{folder}/resultats_{version}.txt", "w", encoding="utf-8") as f:
        f.write("=====================================\n")
        f.write(f"VERSION : {version}\n")
        f.write(f"DATASET : {dataset_name}\n")
        f.write(f"MIN CONFIDENCE : {min_confidence}\n")
        f.write(f"MIN LIFT : {min_lift}\n")
        f.write(f"TEMPS D'EXECUTION : {execution_time:.4f} sec\n")
        f.write(f"NOMBRE D'ITEMSETS : {len(itemsets)}\n")
        f.write(f"NOMBRE DE REGLES : {len(rules)}\n")
        f.write("=====================================\n\n")

        f.write("----- ITEMSETS FREQUENTS -----\n")
        for itemset, support in sorted(itemsets.items(), key=lambda x: (len(x[0]), sorted(list(x[0])))):
            f.write(f"{set(itemset)} | support = {support:.4f}\n")

        f.write("\n----- REGLES D'ASSOCIATION -----\n")
        for ant, cons, sup, conf, lift in rules:
            f.write(f"{set(ant)} ==> {set(cons)} | support = {sup:.4f} | confidence = {conf:.4f} | lift = {lift:.4f}\n")


# -------------------------------
# BLOC PRINCIPAL D’EXÉCUTION
# -------------------------------
if __name__ == "__main__":

    # Nom de la version
    version = "dynamic_iqr_lift"

    # Nom du dataset
    dataset_name = "cleaned_transactions.txt"

    # Paramètres principaux
    min_confidence = 0.8
    min_lift = 1.2

    # 1. Chargement des transactions depuis le fichier texte
    data = load_transactions(dataset_name)

    # 2. Début du chrono
    start_time = time.time()

    # 3. Lancement de l'algorithme amélioré
    itemsets, rules = run_apriori_dynamic_iqr_lift(
        data,
        min_confidence=min_confidence,
        min_lift=min_lift
    )

    # 4. Fin du chrono
    end_time = time.time()
    execution_time = end_time - start_time

    # 5. Affichage des règles trouvées
    print("\n--- RÈGLES GÉNÉRÉES ---")
    for ant, cons, sup, conf, lift in rules:
        print(f"SI {set(ant)} ==> ALORS {set(cons)} (Support: {sup:.2f}, Conf: {conf:.2f}, Lift: {lift:.2f})")

    print("\n--- RÉSUMÉ ---")
    print(f"Version : {version}")
    print(f"Transactions : {len(data)}")
    print(f"Nombre d'itemsets fréquents : {len(itemsets)}")
    print(f"Nombre de règles : {len(rules)}")
    print(f"Temps d'exécution : {execution_time:.4f} secondes")

    # 6. Sauvegarde CSV
    save_summary_results(
        version=version,
        dataset_name=dataset_name,
        min_confidence=min_confidence,
        min_lift=min_lift,
        n_transactions=len(data),
        nb_itemsets=len(itemsets),
        nb_rules=len(rules),
        execution_time=execution_time
    )

    # 7. Sauvegarde détaillée TXT
    save_detailed_results(
        version=version,
        itemsets=itemsets,
        rules=rules,
        min_confidence=min_confidence,
        min_lift=min_lift,
        execution_time=execution_time,
        dataset_name=dataset_name
    )

    print("\n✅ Résultats sauvegardés avec succès dans le dossier 'experiences/'")