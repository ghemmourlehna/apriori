# On importe defaultdict depuis collections
# Il permet de compter facilement les occurrences sans vérifier si la clé existe
from collections import defaultdict

# On importe combinations pour générer les règles d'association
from itertools import combinations

# Imports pour calculs, temps et sauvegarde
import time
import csv
import os
import math


# -------------------------------
# FONCTION 1 : Chargement des transactions
# -------------------------------
def load_transactions(filename):
    """
    Charge les transactions depuis un fichier texte.
    Chaque ligne du fichier représente une transaction.
    
    Exemple :
    pain,lait,beurre
    lait,beurre
    pain,oeufs
    """
    transactions = []

    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            transactions.append(line.strip().split(','))

    return transactions


# -------------------------------
# FONCTION 2 : Calcul du minsup dynamique
# -------------------------------
def dynamic_minsup(n_transactions):
    """
    Calcule automatiquement le support minimum
    selon la formule :
    
        minsup = max(0.01, 2 / sqrt(N))
    
    où :
    - N = nombre total de transactions
    
    Pourquoi ?
    - Si le dataset est petit, minsup sera plus grand
    - Si le dataset est grand, minsup sera plus petit
    - On impose un minimum de 0.01 pour éviter un seuil trop faible
    """
    minsup = max(0.01, 2 / math.sqrt(n_transactions))
    return minsup


# -------------------------------
# FONCTION 3 : Trouver les itemsets fréquents de taille 1
# -------------------------------
def get_frequent_1_itemsets(transactions, min_support):
    """
    Trouve les 1-itemsets fréquents.
    Chaque item seul est compté dans toutes les transactions.
    """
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
    """
    Génère les candidats de taille k
    à partir des itemsets fréquents de taille k-1.
    """
    candidates = set()
    list_frequent = list(frequent_itemsets.keys())

    for i in range(len(list_frequent)):
        for j in range(i + 1, len(list_frequent)):
            union_set = list_frequent[i] | list_frequent[j]

            # On ne garde que les unions de taille exactement k
            if len(union_set) == k:
                candidates.add(union_set)

    return candidates


# -------------------------------
# FONCTION 5 : Algorithme Apriori complet
# -------------------------------
def run_apriori_dynamic_minsup(transactions, min_confidence):
    """
    Version améliorée de Apriori :
    👉 min_support est calculé automatiquement avec 2/sqrt(N)
    
    Cette fonction :
    1) calcule le minsup dynamique
    2) trouve tous les itemsets fréquents
    3) génère les règles d'association avec support, confiance et lift
    """

    # Nombre total de transactions
    n = len(transactions)

    # -------------------------------
    # AMÉLIORATION PRINCIPALE
    # -------------------------------
    # Ici on remplace le minsup fixe par un minsup dynamique
    min_support = dynamic_minsup(n)

    print("=====================================")
    print(" APRIORI + SUPPORT DYNAMIQUE 2/sqrt(N)")
    print("=====================================")
    print(f"Nombre de transactions : {n}")
    print(f"Support minimum dynamique calculé : {min_support:.4f}")
    print(f"Confiance minimum : {min_confidence}")
    print("=====================================\n")

    # Dictionnaire global de tous les itemsets fréquents
    all_frequent_itemsets = {}

    # -------------------------------
    # ÉTAPE 1 : 1-itemsets fréquents
    # -------------------------------
    current_frequent = get_frequent_1_itemsets(transactions, min_support)
    all_frequent_itemsets.update(current_frequent)

    print(f"Taille 1 : {len(current_frequent)} itemsets fréquents trouvés.")

    # Taille initiale suivante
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

        # Dictionnaire pour compter les occurrences des candidats
        current_counts = defaultdict(int)

        # Comptage du support
        for transaction in transactions:
            transaction_set = set(transaction)

            for cand in candidates:
                if cand.issubset(transaction_set):
                    current_counts[cand] += 1

        # Filtrage selon le minsup dynamique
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

    for itemset, support in all_frequent_itemsets.items():
        if len(itemset) > 1:
            for i in range(1, len(itemset)):
                for antecedent in combinations(itemset, i):
                    antecedent = frozenset(antecedent)
                    consequent = itemset - antecedent

                    support_antecedent = all_frequent_itemsets[antecedent]
                    support_consequent = all_frequent_itemsets.get(consequent, 0)

                    # Confiance = support(itemset complet) / support(antécédent)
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

    # On retourne aussi le minsup calculé pour le sauvegarder
    return all_frequent_itemsets, rules, min_support


# -------------------------------
# FONCTION 6 : Sauvegarde CSV résumé
# -------------------------------
def save_summary_results(version, dataset_name, min_support, min_confidence,
                         n_transactions, nb_itemsets, nb_rules, execution_time,
                         output_csv="experiences/resultats_comparaison.csv"):
    """
    Sauvegarde une ligne de résumé dans un CSV global.
    Ce fichier servira plus tard pour tracer des graphes.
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
            round(min_support, 4),
            min_confidence,
            n_transactions,
            nb_itemsets,
            nb_rules,
            round(execution_time, 4)
        ])


# -------------------------------
# FONCTION 7 : Sauvegarde détaillée TXT
# -------------------------------
def save_detailed_results(version, itemsets, rules, min_support, min_confidence,
                          execution_time, dataset_name):
    """
    Sauvegarde les résultats détaillés :
    - résumé global
    - itemsets
    - règles (avec lift)
    """

    folder = f"experiences/{version}"
    os.makedirs(folder, exist_ok=True)

    # Fichier complet
    with open(f"{folder}/resultats_{version}.txt", "w", encoding="utf-8") as f:
        f.write("=====================================\n")
        f.write(f"VERSION : {version}\n")
        f.write(f"DATASET : {dataset_name}\n")
        f.write(f"MIN SUPPORT : {min_support:.4f}\n")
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

    # Itemsets seuls
    with open(f"{folder}/itemsets_{version}.txt", "w", encoding="utf-8") as f:
        for itemset, support in sorted(itemsets.items(), key=lambda x: (len(x[0]), sorted(list(x[0])))):
            f.write(f"{set(itemset)} | support = {support:.4f}\n")

    # Règles seules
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

    # Nom de cette version pour la comparaison
    version = "dynamic_minsup_2_sqrtN"

    # Nom du dataset
    dataset_name = "cleaned_transactions.txt"

    # Seule la confiance reste fixée manuellement
    min_confidence = 0.8

    # 1) Chargement des transactions
    data = load_transactions(dataset_name)

    # 2) Début du chronométrage
    start_time = time.time()

    # 3) Lancement de Apriori amélioré
    itemsets, rules, min_support = run_apriori_dynamic_minsup(
        data,
        min_confidence=min_confidence
    )

    # 4) Fin du chronométrage
    end_time = time.time()
    execution_time = end_time - start_time

    # 5) Affichage console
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
    print(f"Support dynamique utilisé : {min_support:.4f}")
    print(f"Nombre d'itemsets fréquents : {len(itemsets)}")
    print(f"Nombre de règles : {len(rules)}")
    print(f"Temps d'exécution : {execution_time:.4f} secondes")

    # 6) Sauvegarde CSV pour comparaison future
    save_summary_results(
        version=version,
        dataset_name=dataset_name,
        min_support=min_support,
        min_confidence=min_confidence,
        n_transactions=len(data),
        nb_itemsets=len(itemsets),
        nb_rules=len(rules),
        execution_time=execution_time
    )

    # 7) Sauvegarde détaillée TXT
    save_detailed_results(
        version=version,
        itemsets=itemsets,
        rules=rules,
        min_support=min_support,
        min_confidence=min_confidence,
        execution_time=execution_time,
        dataset_name=dataset_name
    )

    print("\n✅ Résultats sauvegardés avec succès dans le dossier 'experiences/'")