# On importe defaultdict depuis le module collections
# defaultdict permet de créer un dictionnaire avec une valeur par défaut automatique
from collections import defaultdict

# On importe combinations depuis itertools
# Cette fonction permet de générer toutes les combinaisons possibles d'éléments
from itertools import combinations

# NOUVEAUX IMPORTS pour la sauvegarde, le temps et les calculs statistiques
import time
import csv
import os
import math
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
# FONCTION 2 : Calcul du support d'un itemset
# -------------------------------
def calculate_support(itemset, transactions):
    """
    Calcule le support réel d'un itemset dans toutes les transactions.
    
    support = nombre de transactions contenant l'itemset / nombre total de transactions
    """
    count = 0
    
    for transaction in transactions:
        if itemset.issubset(set(transaction)):
            count += 1
    
    return count / len(transactions)


# -------------------------------
# FONCTION 3 : Calcul du minsup dynamique initial
# -------------------------------
def calculate_dynamic_minsup_weighted(transactions):
    """
    Calcule un support minimum dynamique à partir des fréquences
    des items seuls dans le dataset complet.

    IDÉE :
    - On compte combien de fois chaque item apparaît
    - On récupère Q1 (25%) et Q2 (médiane = 50%)
    - On fait une moyenne pondérée simple : (Q1 + Q2) / 2
    - On divise par le nombre total de transactions pour obtenir un support

    Pourquoi ?
    Parce que :
    - la médiane seule peut ignorer certains cas rares intéressants
    - Q1 permet de mieux tenir compte des items moins fréquents
    - leur moyenne donne un seuil plus équilibré
    """

    # Nombre total de transactions
    total_transactions = len(transactions)

    # Dictionnaire pour compter les occurrences de chaque item
    item_counts = defaultdict(int)

    # Comptage des items individuels
    for transaction in transactions:
        for item in transaction:
            item_counts[item] += 1

    # Si aucun item n'existe, on retourne une valeur minimale de sécurité
    if not item_counts:
        return 0.01

    # Liste des fréquences des items
    counts = np.array(list(item_counts.values()))

    # Calcul des percentiles
    Q1 = np.percentile(counts, 25)   # 25e percentile
    Q2 = np.percentile(counts, 50)   # médiane

    # Moyenne entre Q1 et Q2
    weighted_percentile = (Q1 + Q2) / 2.0

    # Conversion en support relatif
    minsup = weighted_percentile / total_transactions

    # On borne le minsup pour éviter les valeurs extrêmes
    minsup = max(0.01, min(0.5, minsup))

    print(f"\n[INFO] Support minimum dynamique initial calculé : {minsup:.4f}")
    return minsup


# -------------------------------
# FONCTION 4 : Recalcul du minsup dynamique à chaque itération
# -------------------------------
def calculate_dynamic_minsup_current_weighted(frequent_itemsets, transactions):
    """
    Recalcule le minsup dynamique à partir des itemsets fréquents
    trouvés à l'itération actuelle.

    Pourquoi recalculer ?
    Parce que :
    - à mesure qu'on monte en taille (2-itemsets, 3-itemsets, etc.)
    - la distribution des supports change
    - donc un minsup fixe devient moins pertinent

    Cette fonction adapte le seuil au niveau actuel de l'algorithme.
    """

    # Si aucun itemset fréquent n'existe, on retourne un seuil minimal
    if not frequent_itemsets:
        return 0.01

    # On récupère les supports réels de tous les itemsets fréquents actuels
    supports = [calculate_support(itemset, transactions) for itemset in frequent_itemsets]

    # Calcul des percentiles sur les supports
    Q1 = np.percentile(supports, 25)
    Q2 = np.percentile(supports, 50)

    # Moyenne entre Q1 et Q2
    weighted_percentile = (Q1 + Q2) / 2.0

    # On garde une borne basse pour éviter un seuil nul
    new_minsup = max(0.01, weighted_percentile)

    print(f"[INFO] Nouveau support minimum dynamique recalculé : {new_minsup:.4f}")
    return new_minsup


# -------------------------------
# FONCTION 5 : Trouver les itemsets fréquents de taille 1
# -------------------------------
def get_frequent_1_itemsets(transactions, min_support):
    """Trouve les éléments seuls (taille 1) qui respectent le support minimum."""
    
    counts = defaultdict(int)
    
    for transaction in transactions:
        for item in transaction:
            counts[frozenset([item])] += 1
    
    n = len(transactions)
    
    return {
        itemset: count/n
        for itemset, count in counts.items()
        if count/n >= min_support
    }


# -------------------------------
# FONCTION 6 : Génération des candidats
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
# FONCTION 7 : Algorithme Apriori avec minsup dynamique
# -------------------------------
def run_apriori_dynamic(transactions, min_confidence):
    """
    Version améliorée de ton Apriori classique.

    MODIFICATION PRINCIPALE :
    On remplace le support minimum FIXE par un support minimum DYNAMIQUE.

    Différence avec ton algo classique :
    - Avant : min_support était fixé une seule fois (ex: 0.1)
    - Maintenant :
        1) on calcule un minsup initial à partir des données
        2) on le recalcule à chaque niveau k
    """

    # Nombre total de transactions
    n = len(transactions)

    # Dictionnaire global de tous les itemsets fréquents
    all_frequent_itemsets = {}

    # -------------------------------
    # ÉTAPE 1 : Calcul du minsup dynamique initial
    # -------------------------------
    min_support = calculate_dynamic_minsup_weighted(transactions)

    # -------------------------------
    # ÉTAPE 2 : Trouver les itemsets fréquents de taille 1
    # -------------------------------
    current_frequent = get_frequent_1_itemsets(transactions, min_support)
    all_frequent_itemsets.update(current_frequent)

    print(f"Taille 1 : {len(current_frequent)} itemsets fréquents trouvés.")

    # On commence ensuite avec les itemsets de taille 2
    k = 2

    # Tant qu'on trouve encore des itemsets fréquents
    while current_frequent:

        # -------------------------------
        # NOUVELLE MODIFICATION IMPORTANTE :
        # recalcul du minsup dynamique AVANT chaque nouvelle taille
        # -------------------------------
        # On adapte le seuil aux itemsets fréquents du niveau précédent
        current_min_support = calculate_dynamic_minsup_current_weighted(
            list(current_frequent.keys()), transactions
        )

        print(f"\n[INFO] Taille {k} -> support minimum utilisé : {current_min_support:.4f}")

        # -------------------------------
        # ÉTAPE 3 : Générer les candidats de taille k
        # -------------------------------
        candidates = generate_candidates(current_frequent, k)

        # Si aucun candidat n'est généré, on arrête
        if not candidates:
            break

        current_counts = defaultdict(int)

        # -------------------------------
        # ÉTAPE 4 : Compter le support des candidats
        # -------------------------------
        for transaction in transactions:
            transaction_set = set(transaction)

            for cand in candidates:
                if cand.issubset(transaction_set):
                    current_counts[cand] += 1

        # -------------------------------
        # ÉTAPE 5 : Filtrer les candidats avec le minsup DYNAMIQUE
        # -------------------------------
        current_frequent = {
            itemset: count/n
            for itemset, count in current_counts.items()
            if count/n >= current_min_support
        }

        # Si aucun itemset fréquent n'a été trouvé, on arrête
        if not current_frequent:
            break

        # On ajoute les itemsets fréquents trouvés au dictionnaire global
        all_frequent_itemsets.update(current_frequent)

        print(f"Taille {k} : {len(current_frequent)} itemsets fréquents trouvés.")

        # Taille suivante
        k += 1

    # -------------------------------
    # ÉTAPE 6 : Génération des règles d'association
    # -------------------------------
    rules = []

    for itemset, support in all_frequent_itemsets.items():
        if len(itemset) > 1:
            for i in range(1, len(itemset)):
                for antecedent in combinations(itemset, i):
                    antecedent = frozenset(antecedent)
                    consequent = itemset - antecedent

                    support_antecedent = all_frequent_itemsets[antecedent]
                    support_consequent = all_frequent_itemsets.get(consequent, 0)

                    confidence = support / support_antecedent

                    # --- CALCUL DU LIFT ---
                    # lift = confidence / support(conséquent)
                    # lift > 1 : association positive (les items s'attirent)
                    # lift = 1 : indépendance
                    # lift < 1 : association négative (les items se repoussent)
                    if support_consequent > 0:
                        lift = confidence / support_consequent
                    else:
                        lift = 0

                    if confidence >= min_confidence:
                        rules.append((antecedent, consequent, support, confidence, lift))

    return all_frequent_itemsets, rules


# -------------------------------
# FONCTION 8 : Sauvegarde CSV (résumé)
# -------------------------------
def save_summary_results(version, dataset_name, min_support_info, min_confidence,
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
                "min_support",
                "min_confidence",
                "nb_transactions",
                "nb_itemsets",
                "nb_rules",
                "execution_time_sec"
            ])

        writer.writerow([
            version,
            dataset_name,
            min_support_info,
            min_confidence,
            n_transactions,
            nb_itemsets,
            nb_rules,
            round(execution_time, 4)
        ])


# -------------------------------
# FONCTION 9 : Sauvegarde détaillée TXT
# -------------------------------
def save_detailed_results(version, itemsets, rules, min_support_info, min_confidence,
                          execution_time, dataset_name):
    """
    Sauvegarde les résultats détaillés dans des fichiers texte.
    """

    folder = f"experiences/{version}"
    os.makedirs(folder, exist_ok=True)

    # 1) Sauvegarde complète
    with open(f"{folder}/resultats_{version}.txt", "w", encoding="utf-8") as f:
        f.write("=====================================\n")
        f.write(f"VERSION : {version}\n")
        f.write(f"DATASET : {dataset_name}\n")
        f.write(f"MIN SUPPORT : {min_support_info}\n")
        f.write(f"MIN CONFIDENCE : {min_confidence}\n")
        f.write(f"TEMPS D'EXECUTION : {execution_time:.4f} sec\n")
        f.write(f"NOMBRE D'ITEMSETS : {len(itemsets)}\n")
        f.write(f"NOMBRE DE REGLES : {len(rules)}\n")
        f.write("=====================================\n\n")

        f.write("----- ITEMSETS FREQUENTS -----\n")
        for itemset, support in sorted(itemsets.items(), key=lambda x: (len(x[0]), sorted(list(x[0])))):
            f.write(f"{set(itemset)} | support = {support:.4f}\n")

        f.write("\n----- REGLES D'ASSOCIATION -----\n")
        # --- LIFT : ajout dans la sauvegarde complète ---
        for ant, cons, sup, conf, lift in rules:
            f.write(
                f"{set(ant)} ==> {set(cons)} | "
                f"support = {sup:.4f} | "
                f"confidence = {conf:.4f} | "
                f"lift = {lift:.4f}\n"
            )

    # 2) Sauvegarde itemsets seulement
    with open(f"{folder}/itemsets_{version}.txt", "w", encoding="utf-8") as f:
        for itemset, support in sorted(itemsets.items(), key=lambda x: (len(x[0]), sorted(list(x[0])))):
            f.write(f"{set(itemset)} | support = {support:.4f}\n")

    # 3) Sauvegarde règles seulement
    # --- LIFT : ajout dans le fichier règles ---
    with open(f"{folder}/regles_{version}.txt", "w", encoding="utf-8") as f:
        for ant, cons, sup, conf, lift in rules:
            f.write(
                f"{set(ant)} ==> {set(cons)} | "
                f"support = {sup:.4f} | "
                f"confidence = {conf:.4f} | "
                f"lift = {lift:.4f}\n"
            )


# -------------------------------
# BLOC PRINCIPAL D'EXÉCUTION
# -------------------------------
if __name__ == "__main__":

    # Nom de la version actuelle
    version = "dynamic_minsup"

    # Nom du dataset
    dataset_name = "cleaned_transactions.txt"

    # Paramètre confiance (on garde fixe pour comparer proprement)
    min_confidence = 0.8

    # 1. Chargement des transactions depuis le fichier texte
    data = load_transactions(dataset_name)

    # 2. Début du chrono
    start_time = time.time()

    # 3. Lancement de l'algorithme Apriori amélioré
    itemsets, rules = run_apriori_dynamic(data, min_confidence=min_confidence)

    # 4. Fin du chrono
    end_time = time.time()
    execution_time = end_time - start_time

    # 5. Affichage des règles trouvées
    print("\n--- RÈGLES GÉNÉRÉES ---")
    # --- LIFT : ajout dans l'affichage console ---
    for ant, cons, sup, conf, lift in rules:
        print(
            f"SI {set(ant)} ==> ALORS {set(cons)} "
            f"(Support: {sup:.2f}, Conf: {conf:.2f}, Lift: {lift:.2f})"
        )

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
        min_support_info="dynamic_weighted(Q1,Q2)",
        min_confidence=min_confidence,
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
        min_support_info="dynamic_weighted(Q1,Q2)",
        min_confidence=min_confidence,
        execution_time=execution_time,
        dataset_name=dataset_name
    )

    print("\n✅ Résultats sauvegardés avec succès dans le dossier 'experiences/'")