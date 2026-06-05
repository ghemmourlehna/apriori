# Nouvelle amélioration : Parallel Block Processing (PBP)
# =========================================================
# IMPORTS
# =========================================================

from collections import defaultdict
from itertools import combinations
from multiprocessing import Pool, cpu_count
import math
import time
import csv
import os


# =========================================================
# FONCTION 1 : Chargement des transactions
# =========================================================
def load_transactions(filename):
    """
    Charge les données depuis un fichier texte.
    Chaque ligne = une transaction (items séparés par des virgules)
    """
    transactions = []
    with open(filename, 'r') as f:
        for line in f:
            transactions.append(line.strip().split(','))
    return transactions


# =========================================================
# FONCTION 2 : Itemsets fréquents de taille 1
# =========================================================
def get_frequent_1_itemsets(transactions, min_support):
    """
    Calcule les itemsets fréquents de taille 1
    """
    counts = defaultdict(int)

    # Comptage des items
    for transaction in transactions:
        for item in transaction:
            counts[frozenset([item])] += 1

    n = len(transactions)

    # Filtrage par support minimum
    return {
        itemset: count / n
        for itemset, count in counts.items()
        if count / n >= min_support
    }


# =========================================================
# FONCTION 3 : Génération des candidats
# =========================================================
def generate_candidates(frequent_itemsets, k):
    """
    Génère les itemsets candidats de taille k
    """
    candidates = set()
    list_frequent = list(frequent_itemsets.keys())

    for i in range(len(list_frequent)):
        for j in range(i + 1, len(list_frequent)):
            union_set = list_frequent[i] | list_frequent[j]

            # On garde seulement les unions de taille k
            if len(union_set) == k:
                candidates.add(union_set)

    return candidates


# =========================================================
# NOUVELLE FONCTION : Division du dataset
# =========================================================
def split_dataset(dataset, k):
    """
    Divise le dataset en k blocs
    """
    chunk_size = math.ceil(len(dataset) / k)
    return [dataset[i:i + chunk_size] for i in range(0, len(dataset), chunk_size)]


# =========================================================
# NOUVELLE FONCTION : Calcul support sur un bloc
# =========================================================
def count_support_block(args):
    """
    Calcule le support des candidats sur un bloc
    (exécuté en parallèle)
    """
    block, candidates = args
    local_counts = defaultdict(int)

    for transaction in block:
        transaction_set = set(transaction)

        for cand in candidates:
            if cand.issubset(transaction_set):
                local_counts[cand] += 1

    return local_counts


# =========================================================
# NOUVELLE FONCTION : Fusion des résultats
# =========================================================
def merge_counts(counts_list):
    """
    Fusionne les résultats des différents blocs
    """
    global_counts = defaultdict(int)

    for counts in counts_list:
        for item, count in counts.items():
            global_counts[item] += count

    return global_counts


# =========================================================
# FONCTION PRINCIPALE : Apriori PARALLÈLE
# =========================================================
def run_apriori_parallel(transactions, min_support, min_confidence):
    """
    Version parallèle de l'algorithme Apriori
    """

    n = len(transactions)
    all_frequent_itemsets = {}

    # -------------------------------
    # Paramètres parallélisme
    # -------------------------------
    nbCPU = cpu_count()   # nombre de cœurs
    alpha = 2             # facteur d'ajustement
    K = nbCPU * alpha     # nombre de blocs

    print(f"CPU utilisés : {nbCPU}")
    print(f"Nombre de blocs : {K}")

    # Division du dataset
    blocks = split_dataset(transactions, K)

    # -------------------------------
    # Étape 1 : itemsets de taille 1
    # -------------------------------
    current_frequent = get_frequent_1_itemsets(transactions, min_support)
    all_frequent_itemsets.update(current_frequent)

    k = 2

    # -------------------------------
    # Boucle principale Apriori
    # -------------------------------
    while current_frequent:

        # Génération des candidats
        candidates = generate_candidates(current_frequent, k)

        if not candidates:
            break

        # -------------------------------
        # PARALLÉLISME
        # -------------------------------
        args = [(block, candidates) for block in blocks]

        # Pool de processus
        with Pool(nbCPU) as p:
            results = p.map(count_support_block, args)

        # Fusion des résultats
        current_counts = merge_counts(results)

        # -------------------------------
        # Filtrage des itemsets fréquents
        # -------------------------------
        current_frequent = {
            itemset: count / n
            for itemset, count in current_counts.items()
            if count / n >= min_support
        }

        if not current_frequent:
            break

        all_frequent_itemsets.update(current_frequent)

        print(f"Taille {k} : {len(current_frequent)} itemsets fréquents")
        k += 1

    # =========================================================
    # GÉNÉRATION DES RÈGLES D'ASSOCIATION
    # =========================================================
    rules = []

    for itemset, support in all_frequent_itemsets.items():
        if len(itemset) > 1:

            for i in range(1, len(itemset)):
                for antecedent in combinations(itemset, i):

                    antecedent = frozenset(antecedent)
                    consequent = itemset - antecedent

                    support_antecedent = all_frequent_itemsets[antecedent]
                    support_consequent = all_frequent_itemsets[consequent]

                    confidence = support / support_antecedent

                    # Calcul du lift
                    lift = confidence / support_consequent

                    if confidence >= min_confidence:
                        rules.append((antecedent, consequent, support, confidence, lift))

    return all_frequent_itemsets, rules


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":

    version = "parallel"
    dataset_name = "cleaned_transactions.txt"

    min_support = 0.1
    min_confidence = 0.8

    # Chargement des données
    data = load_transactions(dataset_name)

    # Chrono
    start_time = time.time()

    # Exécution
    itemsets, rules = run_apriori_parallel(
        data,
        min_support=min_support,
        min_confidence=min_confidence
    )

    end_time = time.time()
    execution_time = end_time - start_time

    # Affichage
    print("\n--- RÈGLES ---")
    for ant, cons, sup, conf, lift in rules:
        print(
            f"{set(ant)} ==> {set(cons)} "
            f"(Sup={sup:.2f}, Conf={conf:.2f}, Lift={lift:.2f})"
        )

    print("\n--- RÉSUMÉ ---")
    print(f"Version : {version}")
    print(f"Transactions : {len(data)}")
    print(f"Itemsets : {len(itemsets)}")
    print(f"Règles : {len(rules)}")
    print(f"Temps : {execution_time:.4f} sec")