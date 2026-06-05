# On importe defaultdict depuis le module collections
from collections import defaultdict

# On importe combinations depuis itertools
from itertools import combinations

# NOUVEAUX IMPORTS pour sauvegarder les résultats
import time
import csv
import os


# -------------------------------
# FONCTION 1 : Chargement des transactions
# -------------------------------
def load_transactions(filename):
    """Charge les données nettoyées et les transforme en liste de listes."""
    transactions = []
    with open(filename, 'r') as f:
        for line in f:
            transactions.append(line.strip().split(','))
    return transactions


# -------------------------------
# FONCTION 2 : Trouver les itemsets fréquents de taille 1
# -------------------------------
def get_frequent_1_itemsets(transactions, min_support):
    """Trouve les éléments seuls (taille 1) qui respectent le support minimum."""
    counts = defaultdict(int)

    for transaction in transactions:
        for item in transaction:
            counts[frozenset([item])] += 1

    n = len(transactions)

    return {itemset: count/n for itemset, count in counts.items() if count/n >= min_support}


# -------------------------------
# FONCTION 3 : Génération des candidats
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
# FONCTION 4 : Algorithme Apriori complet
# -------------------------------
def run_apriori(transactions, min_support, min_confidence):
    """Fonction principale qui exécute toutes les étapes de l'algorithme."""
    n = len(transactions)
    all_frequent_itemsets = {}

    current_frequent = get_frequent_1_itemsets(transactions, min_support)
    all_frequent_itemsets.update(current_frequent)

    k = 2

    while current_frequent:
        candidates = generate_candidates(current_frequent, k)
        current_counts = defaultdict(int)

        for transaction in transactions:
            transaction_set = set(transaction)
            for cand in candidates:
                if cand.issubset(transaction_set):
                    current_counts[cand] += 1

        current_frequent = {
            itemset: count/n
            for itemset, count in current_counts.items()
            if count/n >= min_support
        }

        if not current_frequent:
            break

        all_frequent_itemsets.update(current_frequent)

        print(f"Taille {k} : {len(current_frequent)} itemsets fréquents trouvés.")
        k += 1

    # -------------------------------
    # Génération des règles d'association
    # -------------------------------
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

                    # --- CALCUL DU LIFT ---
                    # lift = P(antécédent ∪ conséquent) / (P(antécédent) * P(conséquent))
                    # lift > 1 : association positive (les items s'attirent)
                    # lift = 1 : indépendance (pas d'association)
                    # lift < 1 : association négative (les items se repoussent)
                    lift = confidence / support_consequent

                    if confidence >= min_confidence:
                        rules.append((antecedent, consequent, support, confidence, lift))

    return all_frequent_itemsets, rules


# -------------------------------
# NOUVELLE FONCTION 5 : Sauvegarde CSV (résumé)
# -------------------------------
def save_summary_results(version, dataset_name, min_support, min_confidence,
                         n_transactions, nb_itemsets, nb_rules, execution_time,
                         output_csv="experiences/resultats_comparaison.csv"):
    """
    Sauvegarde une ligne de résumé dans un fichier CSV.
    Ce fichier servira plus tard pour faire les graphes.
    """

    # Créer le dossier si inexistant
    os.makedirs("experiences", exist_ok=True)

    # Vérifie si le fichier existe déjà
    file_exists = os.path.isfile(output_csv)

    # Ouvre le fichier CSV en mode ajout
    with open(output_csv, mode='a', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)

        # Si le fichier n'existe pas encore, on écrit l'en-tête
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

        # Ajouter une ligne de résultats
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
# NOUVELLE FONCTION 6 : Sauvegarde détaillée TXT
# -------------------------------
def save_detailed_results(version, itemsets, rules, min_support, min_confidence,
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

    # 2) Sauvegarde itemsets seulement
    with open(f"{folder}/itemsets_{version}.txt", "w", encoding="utf-8") as f:
        for itemset, support in sorted(itemsets.items(), key=lambda x: (len(x[0]), sorted(list(x[0])))):
            f.write(f"{set(itemset)} | support = {support:.4f}\n")

    # 3) Sauvegarde règles seulement (avec lift)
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
    version = "classique"

    # Nom du dataset
    dataset_name = "cleaned_transactions.txt"

    # Paramètres
    min_support = 0.1
    min_confidence = 0.8

    # 1) Chargement des transactions
    data = load_transactions(dataset_name)

    # 2) Démarrage du chrono
    start_time = time.time()

    # 3) Lancement de l'algorithme Apriori
    itemsets, rules = run_apriori(data, min_support=min_support, min_confidence=min_confidence)

    # 4) Fin du chrono
    end_time = time.time()
    execution_time = end_time - start_time

    # 5) Affichage console
    print("\n--- RÈGLES GÉNÉRÉES ---")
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

    # 6) Sauvegarde CSV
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