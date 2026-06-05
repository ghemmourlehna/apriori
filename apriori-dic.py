from collections import defaultdict
from itertools import combinations
import time
import csv
import os

# -------------------------------
# NOUVELLE FONCTION : calcul dynamique de M
# -------------------------------
def compute_M(transactions):
    """
    Calcule automatiquement M en fonction :
    - nombre de transactions
    - longueur moyenne des transactions
    - CPU disponible
    """
    n = len(transactions)
    cpu = os.cpu_count() or 2

    # Longueur moyenne
    avg_len = sum(len(t) for t in transactions) / n if n > 0 else 1

    alpha = 100  # constante empirique équilibrée

    estimated_blocks = int(n / (alpha * avg_len))

    M = min(cpu, estimated_blocks)
    M = max(2, M)

    return M

# -------------------------------
# FONCTION 1 : Chargement
# -------------------------------
def load_transactions(filename):
    transactions = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            transactions.append(line.strip().split(','))
    return transactions

# -------------------------------
# FONCTION 2 : 1-itemsets
# -------------------------------
def get_frequent_1_itemsets(transactions, min_support):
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
# FONCTION 3 : candidats
# -------------------------------
def generate_candidates(frequent_itemsets, k):
    candidates = set()
    list_frequent = list(frequent_itemsets)

    for i in range(len(list_frequent)):
        for j in range(i + 1, len(list_frequent)):
            union_set = list_frequent[i] | list_frequent[j]
            if len(union_set) == k:
                candidates.add(union_set)

    return candidates

# -------------------------------
# FONCTION 4 : propriété Apriori
# -------------------------------
def all_subsets_frequent(candidate, frequent_itemsets_prev):
    for subset in combinations(candidate, len(candidate) - 1):
        if frozenset(subset) not in frequent_itemsets_prev:
            return False
    return True

# -------------------------------
# FONCTION 5 : sauvegarde CSV
# -------------------------------
def save_summary_results(version, dataset_name, min_support, min_confidence,
                         n_transactions, nb_itemsets, nb_rules, execution_time,
                         output_csv="experiences/resultats_comparaison.csv"):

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
            min_support,
            min_confidence,
            n_transactions,
            nb_itemsets,
            nb_rules,
            round(execution_time, 4)
        ])

# -------------------------------
# FONCTION 6 : sauvegarde détaillée
# -------------------------------
def save_detailed_results(version, itemsets, rules, min_support, min_confidence,
                          execution_time, dataset_name):

    folder = f"experiences/{version}"
    os.makedirs(folder, exist_ok=True)

    with open(f"{folder}/resultats_{version}.txt", "w", encoding="utf-8") as f:
        f.write("=====================================\n")
        f.write(f"VERSION : {version}\n")
        f.write(f"DATASET : {dataset_name}\n")
        f.write(f"MIN SUPPORT : {min_support}\n")
        f.write(f"MIN CONFIDENCE : {min_confidence}\n")
        f.write(f"TEMPS D'EXECUTION : {execution_time:.4f} sec\n")
        f.write(f"NOMBRE D'ITEMSETS : {len(itemsets)}\n")
        f.write(f"NOMBRE DE REGLES : {len(rules)}\n")
        f.write("=====================================\n\n")

        f.write("----- ITEMSETS FREQUENTS -----\n")
        for itemset, support in sorted(itemsets.items(), key=lambda x: (len(x[0]), sorted(list(x[0])))):
            f.write(f"{set(itemset)} | support = {support:.4f}\n")

        f.write("\n----- REGLES D'ASSOCIATION -----\n")
        for ant, cons, sup, conf, lift in rules:
            f.write(
                f"{set(ant)} ==> {set(cons)} | "
                f"support = {sup:.4f} | "
                f"confidence = {conf:.4f} | "
                f"lift = {lift:.4f}\n"
            )

    with open(f"{folder}/itemsets_{version}.txt", "w", encoding="utf-8") as f:
        for itemset, support in sorted(itemsets.items(), key=lambda x: (len(x[0]), sorted(list(x[0])))):
            f.write(f"{set(itemset)} | support = {support:.4f}\n")

    with open(f"{folder}/regles_{version}.txt", "w", encoding="utf-8") as f:
        for ant, cons, sup, conf, lift in rules:
            f.write(
                f"{set(ant)} ==> {set(cons)} | "
                f"support = {sup:.4f} | "
                f"confidence = {conf:.4f} | "
                f"lift = {lift:.4f}\n"
            )

# -------------------------------
# FONCTION 7 : DIC
# -------------------------------
def run_apriori_dic(transactions, min_support, min_confidence, M=None):

    n = len(transactions)

    # M dynamique basé sur le dataset
    if M is None:
        M = compute_M(transactions)

    print(f"\n🔧 M choisi automatiquement : {M} blocs")

    all_frequent_itemsets = {}

    current_frequent = get_frequent_1_itemsets(transactions, min_support)
    all_frequent_itemsets.update(current_frequent)

    print(f"Taille 1 : {len(current_frequent)} itemsets fréquents trouvés.")

    k = 2
    interval_size = max(1, n // M)

    while current_frequent:

        print(f"\n========== DIC pour la taille {k} ==========")

        candidates = generate_candidates(current_frequent.keys(), k)

        if not candidates:
            break

        print(f"Candidats initiaux générés : {len(candidates)}")

        candidate_counts = defaultdict(int)
        active_candidates = set(candidates)
        discovered_frequents = set()

        for interval_idx in range(M):

            start = interval_idx * interval_size
            end = n if interval_idx == M - 1 else min((interval_idx + 1) * interval_size, n)

            print(f"\n--- Intervalle {interval_idx + 1}/{M} : transactions {start} à {end - 1} ---")

            for transaction in transactions[start:end]:
                transaction_set = set(transaction)
                for cand in active_candidates:
                    if cand.issubset(transaction_set):
                        candidate_counts[cand] += 1

            newly_frequent = set()

            for cand in active_candidates:
                support = candidate_counts[cand] / n
                if support >= min_support and cand not in discovered_frequents:
                    newly_frequent.add(cand)
                    discovered_frequents.add(cand)

            print(f"Nouveaux itemsets fréquents : {len(newly_frequent)}")

            if newly_frequent:
                possible_new_candidates = generate_candidates(
                    discovered_frequents.union(current_frequent.keys()), k + 1
                )

                for new_cand in possible_new_candidates:
                    if new_cand not in active_candidates and new_cand not in all_frequent_itemsets:
                        if all_subsets_frequent(new_cand, discovered_frequents.union(current_frequent.keys())):
                            active_candidates.add(new_cand)

                print(f"Candidats actifs après extension : {len(active_candidates)}")

        current_frequent = {
            cand: candidate_counts[cand] / n
            for cand in discovered_frequents
            if len(cand) == k and (candidate_counts[cand] / n) >= min_support
        }

        if not current_frequent:
            break

        all_frequent_itemsets.update(current_frequent)

        print(f"\nTaille {k} : {len(current_frequent)} itemsets fréquents.")

        k += 1

    # -------------------------------
    # Génération des règles
    # -------------------------------
    rules = []

    for itemset, support in all_frequent_itemsets.items():
        if len(itemset) > 1:
            for i in range(1, len(itemset)):
                for antecedent in combinations(itemset, i):
                    antecedent = frozenset(antecedent)
                    consequent = itemset - antecedent

                    if antecedent in all_frequent_itemsets:
                        support_antecedent = all_frequent_itemsets[antecedent]
                        confidence = support / support_antecedent

                        support_consequent = all_frequent_itemsets.get(consequent, 0)
                        lift = confidence / support_consequent if support_consequent > 0 else 0

                        if confidence >= min_confidence:
                            rules.append((antecedent, consequent, support, confidence, lift))

    return all_frequent_itemsets, rules

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":

    version = "dic_auto_M"
    dataset_name = "cleaned_transactions.txt"

    min_support = 0.1
    min_confidence = 0.8

    M = None  # automatique

    data = load_transactions(dataset_name)

    start_time = time.time()

    itemsets, rules = run_apriori_dic(
        data,
        min_support=min_support,
        min_confidence=min_confidence,
        M=M
    )

    execution_time = time.time() - start_time

    print("\n--- RÈGLES GÉNÉRÉES ---")
    for ant, cons, sup, conf, lift in rules:
        print(
            f"SI {set(ant)} ==> ALORS {set(cons)} "
            f"(Support: {sup:.2f}, Conf: {conf:.2f}, Lift: {lift:.2f})"
        )

    print("\n--- RÉSUMÉ ---")
    print(f"Version : {version}")
    print(f"Transactions : {len(data)}")
    print(f"Itemsets : {len(itemsets)}")
    print(f"Règles : {len(rules)}")
    print(f"Temps : {execution_time:.4f} sec")

    save_summary_results(
        version,
        dataset_name,
        min_support,
        min_confidence,
        len(data),
        len(itemsets),
        len(rules),
        execution_time
    )

    save_detailed_results(
        version,
        itemsets,
        rules,
        min_support,
        min_confidence,
        execution_time,
        dataset_name
    )

    print("\n✅ Résultats sauvegardés.")