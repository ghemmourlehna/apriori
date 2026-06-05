# ============================================================
#  VERSION COMBINÉE "ULTIMATE"
#  PBP + DIC + sqrtN + IQR dynamique + filtre lift
# ============================================================
#
#  Pipeline :
#   1) minsup initial    = max(0.01, 2/√N)          [sqrtN]
#   2) Parcours DIC      = blocs séquentiels         [DIC]
#   3) Comptage interne  = parallélisé par PBP       [PBP]
#   4) minsup par niveau = médiane + 0.3×IQR + 0.05×std [IQR]
#   5) Filtre règles     = lift >= min_lift           [lift]
# ============================================================

from collections import defaultdict
from itertools import combinations
from multiprocessing import Pool, cpu_count
import math
import time
import csv
import os
import numpy as np


# ============================================================
#  FONCTION 1 : Chargement des transactions
# ============================================================
def load_transactions(filename):
    transactions = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            t = line.strip().split(',')
            if t and t[0]:
                transactions.append(t)
    return transactions


# ============================================================
#  FONCTION 2 : minsup initial — 2/√N  [sqrtN]
# ============================================================
def compute_minsup_sqrtn(n):
    """
    Calcule le support minimum initial selon la formule :
        minsup = max(0.01, 2 / sqrt(N))
    Plus le dataset est grand, plus le seuil est bas,
    ce qui permet de capturer les patterns rares.
    """
    return max(0.01, 2 / math.sqrt(n))


# ============================================================
#  FONCTION 3 : minsup dynamique par niveau — IQR  [IQR]
# ============================================================
def compute_minsup_iqr(support_values, coeff_iqr=0.3, coeff_std=0.05):
    """
    Recalcule le minsup à chaque niveau k selon :
        minsup_k = médiane + 0.3 × IQR + 0.05 × std
    où :
        - médiane  : robustesse face aux valeurs extrêmes
        - IQR      : variabilité centrale (Q3 - Q1)
        - std      : dispersion globale
    Borné entre 0.01 et 0.9 pour éviter les valeurs absurdes.
    """
    if not support_values:
        return 0.01
    arr = np.array(support_values)
    q1  = np.percentile(arr, 25)
    q3  = np.percentile(arr, 75)
    iqr = q3 - q1
    minsup = np.median(arr) + coeff_iqr * iqr + coeff_std * np.std(arr)
    return max(0.01, min(0.9, minsup))


# ============================================================
#  FONCTION 4 : Calcul du M automatique  [DIC]
# ============================================================
def compute_M(transactions):
    """
    Calcule automatiquement M (nombre de blocs DIC) selon :
        M = max(2, min(nbCPU, n / (alpha × avg_len)))
    où alpha = 100 est une constante empirique.
    """
    n      = len(transactions)
    cpu    = os.cpu_count() or 2
    avg_len = sum(len(t) for t in transactions) / n if n > 0 else 1
    alpha  = 100
    M      = max(2, min(cpu, int(n / (alpha * avg_len))))
    return M


# ============================================================
#  FONCTION 5 : Itemsets fréquents de taille 1
# ============================================================
def get_frequent_1_itemsets(transactions, min_support):
    counts = defaultdict(int)
    for t in transactions:
        for item in t:
            counts[frozenset([item])] += 1
    n = len(transactions)
    return {k: v / n for k, v in counts.items() if v / n >= min_support}


# ============================================================
#  FONCTION 6 : Génération des candidats
# ============================================================
def generate_candidates(frequent_itemsets, k):
    candidates = set()
    lst = list(frequent_itemsets)
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            u = lst[i] | lst[j]
            if len(u) == k:
                candidates.add(u)
    return candidates


# ============================================================
#  FONCTION 7 : Vérification propriété Apriori
# ============================================================
def all_subsets_frequent(candidate, frequent_set):
    for subset in combinations(candidate, len(candidate) - 1):
        if frozenset(subset) not in frequent_set:
            return False
    return True


# ============================================================
#  FONCTION 8 : Comptage sur un sous-bloc  [PBP]
# ============================================================
def count_support_subblock(args):
    """
    Compte le support des candidats sur un sous-bloc du dataset.
    Exécuté en parallèle via multiprocessing.Pool.
    """
    subblock, candidates = args
    local_counts = defaultdict(int)
    for transaction in subblock:
        ts = set(transaction)
        for cand in candidates:
            if cand.issubset(ts):
                local_counts[cand] += 1
    return dict(local_counts)


def merge_counts(counts_list):
    """Fusionne les comptages locaux des sous-blocs."""
    global_counts = defaultdict(int)
    for counts in counts_list:
        for item, count in counts.items():
            global_counts[item] += count
    return global_counts


def split_block(block, k):
    """Divise un bloc DIC en k sous-blocs pour le parallélisme PBP."""
    chunk = math.ceil(len(block) / k) if k > 0 else len(block)
    return [block[i:i + chunk] for i in range(0, len(block), chunk)]


# ============================================================
#  FONCTION 9 : ALGORITHME PRINCIPAL — ULTIMATE
# ============================================================
def run_ultimate(transactions, min_confidence, min_lift=1.5):
    """
    Version combinée Ultimate :
      [sqrtN]  minsup initial = max(0.01, 2/√N)
      [DIC]    parcours par M blocs séquentiels
      [PBP]    comptage parallélisé à l'intérieur de chaque bloc
      [IQR]    recalcul du minsup à chaque niveau k
      [lift]   filtre final lift >= min_lift sur les règles

    Paramètres
    ----------
    transactions   : liste de listes
    min_confidence : seuil de confiance minimum (ex: 0.8)
    min_lift       : seuil de lift minimum (ex: 1.5)

    Retourne
    --------
    all_frequent_itemsets : dict  {frozenset → support}
    rules                 : list  [(ant, cons, support, conf, lift)]
    min_support_initial   : float minsup de départ (sqrtN)
    """

    n      = len(transactions)
    nb_cpu = cpu_count() or 2

    # --------------------------------------------------
    # ÉTAPE 1 — minsup initial via sqrtN
    # --------------------------------------------------
    min_support = compute_minsup_sqrtn(n)

    # --------------------------------------------------
    # ÉTAPE 2 — M automatique pour DIC
    # --------------------------------------------------
    M = compute_M(transactions)

    # Nombre de sous-blocs PBP par bloc DIC
    K_pbp = nb_cpu * 2

    print("=" * 50)
    print("  VERSION ULTIMATE : PBP + DIC + sqrtN + IQR + lift")
    print("=" * 50)
    print(f"  Transactions       : {n}")
    print(f"  minsup initial     : {min_support:.4f}  [sqrtN]")
    print(f"  Blocs DIC (M)      : {M}               [DIC]")
    print(f"  Sous-blocs PBP (K) : {K_pbp}               [PBP]")
    print(f"  Confiance min      : {min_confidence}")
    print(f"  Lift min           : {min_lift}")
    print("=" * 50)

    all_fi      = {}
    interval_sz = max(1, n // M)

    # --------------------------------------------------
    # ÉTAPE 3 — 1-itemsets fréquents
    # --------------------------------------------------
    current = get_frequent_1_itemsets(transactions, min_support)
    all_fi.update(current)
    print(f"\nTaille 1 : {len(current)} itemsets fréquents  (minsup={min_support:.4f})")

    k = 2

    # --------------------------------------------------
    # BOUCLE PRINCIPALE
    # --------------------------------------------------
    while current:

        print(f"\n{'='*40}")
        print(f"  Niveau k = {k}")

        # --- [IQR] recalcul du minsup au niveau k ---
        prev_supports = list(current.values())
        minsup_k = compute_minsup_iqr(prev_supports)
        print(f"  minsup niveau {k}   : {minsup_k:.4f}  [IQR]")

        # --- génération des candidats initiaux ---
        candidates = generate_candidates(current.keys(), k)
        if not candidates:
            print(f"  Aucun candidat de taille {k}, arrêt.")
            break
        print(f"  Candidats initiaux : {len(candidates)}")

        cand_counts  = defaultdict(int)
        active       = set(candidates)
        discovered   = set()

        # --- [DIC] parcours séquentiel des blocs ---
        for idx in range(M):
            start = idx * interval_sz
            end   = n if idx == M - 1 else min((idx + 1) * interval_sz, n)
            bloc  = transactions[start:end]

            # --- [PBP] parallélisme à l'intérieur du bloc ---
            subblocks = split_block(bloc, K_pbp)
            args = [(sb, active) for sb in subblocks if sb]
            try:
                with Pool(nb_cpu) as pool:
                    local_results = pool.map(count_support_subblock, args)
            except Exception:
                # fallback séquentiel si multiprocessing indisponible
                local_results = [count_support_subblock(a) for a in args]

            bloc_counts = merge_counts(local_results)
            for cand, cnt in bloc_counts.items():
                cand_counts[cand] += cnt

            # --- [DIC] détection dynamique des fréquents ---
            newly = set()
            for cand in list(active):
                if cand_counts[cand] / n >= minsup_k and cand not in discovered:
                    newly.add(cand)
                    discovered.add(cand)

            # --- [DIC] extension dynamique des candidats ---
            if newly:
                possible = generate_candidates(
                    discovered.union(current.keys()), k + 1
                )
                for nc in possible:
                    if nc not in active and nc not in all_fi:
                        if all_subsets_frequent(nc, discovered.union(current.keys())):
                            active.add(nc)

        # validation finale du niveau k
        current = {
            c: cand_counts[c] / n
            for c in discovered
            if len(c) == k and cand_counts[c] / n >= minsup_k
        }
        if not current:
            break

        all_fi.update(current)
        print(f"  Itemsets validés   : {len(current)}")
        k += 1

    # --------------------------------------------------
    # ÉTAPE 4 — Génération des règles + filtre lift
    # --------------------------------------------------
    rules = []
    for itemset, support in all_fi.items():
        if len(itemset) > 1:
            for i in range(1, len(itemset)):
                for ant in combinations(itemset, i):
                    ant  = frozenset(ant)
                    cons = itemset - ant
                    if ant not in all_fi:
                        continue
                    sup_ant  = all_fi[ant]
                    sup_cons = all_fi.get(cons, 0)
                    if sup_ant == 0 or sup_cons == 0:
                        continue
                    conf = support / sup_ant
                    lift = conf / sup_cons
                    if conf >= min_confidence and lift >= min_lift:
                        rules.append((ant, cons, support, conf, lift))

    return all_fi, rules, min_support


# ============================================================
#  FONCTION 10 : Sauvegarde CSV résumé
# ============================================================
def save_summary(version, dataset, minsup, min_conf, min_lift,
                 n_trans, nb_fi, nb_rules, exec_time,
                 output_csv="experiences/resultats_comparaison.csv"):
    os.makedirs("experiences", exist_ok=True)
    file_exists = os.path.isfile(output_csv)
    with open(output_csv, mode='a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(["version","dataset","min_support","min_confidence",
                        "min_lift","nb_transactions","nb_itemsets","nb_rules",
                        "execution_time_sec"])
        w.writerow([version, dataset, round(minsup,4), min_conf, min_lift,
                    n_trans, nb_fi, nb_rules, round(exec_time,4)])


# ============================================================
#  FONCTION 11 : Sauvegarde détaillée TXT
# ============================================================
def save_detailed(version, itemsets, rules, minsup, min_conf,
                  min_lift, exec_time, dataset):
    folder = f"experiences/{version}"
    os.makedirs(folder, exist_ok=True)

    with open(f"{folder}/resultats_{version}.txt", "w", encoding="utf-8") as f:
        f.write("=" * 50 + "\n")
        f.write(f"VERSION          : {version}\n")
        f.write(f"DATASET          : {dataset}\n")
        f.write(f"MIN SUPPORT init : {minsup:.4f} (sqrtN)\n")
        f.write(f"MIN CONFIDENCE   : {min_conf}\n")
        f.write(f"MIN LIFT         : {min_lift}\n")
        f.write(f"TEMPS EXECUTION  : {exec_time:.4f} sec\n")
        f.write(f"ITEMSETS         : {len(itemsets)}\n")
        f.write(f"RÈGLES           : {len(rules)}\n")
        f.write("=" * 50 + "\n\n")

        f.write("----- ITEMSETS FRÉQUENTS -----\n")
        for it, sup in sorted(itemsets.items(),
                              key=lambda x: (len(x[0]), sorted(x[0]))):
            f.write(f"{set(it)} | support = {sup:.4f}\n")

        f.write("\n----- RÈGLES D'ASSOCIATION -----\n")
        for ant, cons, sup, conf, lift in rules:
            f.write(f"{set(ant)} ==> {set(cons)} | "
                    f"support={sup:.4f} | conf={conf:.4f} | lift={lift:.4f}\n")

    with open(f"{folder}/itemsets_{version}.txt", "w", encoding="utf-8") as f:
        for it, sup in sorted(itemsets.items(),
                              key=lambda x: (len(x[0]), sorted(x[0]))):
            f.write(f"{set(it)} | support = {sup:.4f}\n")

    with open(f"{folder}/regles_{version}.txt", "w", encoding="utf-8") as f:
        for ant, cons, sup, conf, lift in rules:
            f.write(f"{set(ant)} ==> {set(cons)} | "
                    f"support={sup:.4f} | conf={conf:.4f} | lift={lift:.4f}\n")


# ============================================================
#  MAIN
# ============================================================
if __name__ == "__main__":

    VERSION      = "ultimate"
    DATASET      = "cleaned_transactions.txt"
    MIN_CONF     = 0.8
    MIN_LIFT     = 1.5

    data = load_transactions(DATASET)

    start = time.time()
    itemsets, rules, minsup = run_ultimate(
        data,
        min_confidence=MIN_CONF,
        min_lift=MIN_LIFT
    )
    exec_time = time.time() - start

    print("\n--- RÈGLES GÉNÉRÉES ---")
    for ant, cons, sup, conf, lift in rules:
        print(f"  {set(ant)} ==> {set(cons)} "
              f"(sup={sup:.2f}, conf={conf:.2f}, lift={lift:.2f})")

    print("\n--- RÉSUMÉ ---")
    print(f"  Version          : {VERSION}")
    print(f"  Transactions     : {len(data)}")
    print(f"  minsup initial   : {minsup:.4f}")
    print(f"  Itemsets         : {len(itemsets)}")
    print(f"  Règles           : {len(rules)}")
    print(f"  Temps            : {exec_time:.4f} sec")

    save_summary(VERSION, DATASET, minsup, MIN_CONF, MIN_LIFT,
                 len(data), len(itemsets), len(rules), exec_time)

    save_detailed(VERSION, itemsets, rules, minsup, MIN_CONF,
                  MIN_LIFT, exec_time, DATASET)

    print("\n✅ Résultats sauvegardés dans 'experiences/ultimate/'")