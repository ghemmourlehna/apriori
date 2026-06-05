# ============================================================
#  COMPARAISON DES AMÉLIORATIONS APRIORI
#  Versions : classique | dynamic_minsup | dynamic_sqrtn
#             dynamic_iqr_lift | dic_auto_M | dic_sqrtn_lift
#             pbp | ultimate
# ============================================================

from collections import defaultdict
from itertools import combinations
from multiprocessing import Pool, cpu_count
import time
import os
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")


# ============================================================
#  UTILITAIRES COMMUNS
# ============================================================

def load_transactions(filename):
    transactions = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            t = line.strip().split(',')
            if t and t[0]:
                transactions.append(t)
    return transactions


def get_frequent_1_itemsets(transactions, min_support):
    counts = defaultdict(int)
    for transaction in transactions:
        for item in transaction:
            counts[frozenset([item])] += 1
    n = len(transactions)
    return {k: v / n for k, v in counts.items() if v / n >= min_support}


def generate_candidates(frequent_itemsets, k):
    candidates = set()
    lst = list(frequent_itemsets)
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            u = lst[i] | lst[j]
            if len(u) == k:
                candidates.add(u)
    return candidates


def generate_rules(all_frequent_itemsets, min_confidence, min_lift=0.0):
    rules = []
    for itemset, support in all_frequent_itemsets.items():
        if len(itemset) > 1:
            for i in range(1, len(itemset)):
                for ant in combinations(itemset, i):
                    ant = frozenset(ant)
                    cons = itemset - ant
                    if ant not in all_frequent_itemsets:
                        continue
                    sup_ant = all_frequent_itemsets[ant]
                    sup_cons = all_frequent_itemsets.get(cons, 0)
                    if sup_ant == 0 or sup_cons == 0:
                        continue
                    conf = support / sup_ant
                    lift = conf / sup_cons
                    if conf >= min_confidence and lift >= min_lift:
                        rules.append((ant, cons, support, conf, lift))
    return rules


def all_subsets_frequent(candidate, frequent_set):
    for subset in combinations(candidate, len(candidate) - 1):
        if frozenset(subset) not in frequent_set:
            return False
    return True


def calculate_support(itemset, transactions):
    count = sum(1 for t in transactions if itemset.issubset(set(t)))
    return count / len(transactions)


# ============================================================
#  VERSION 1 — CLASSIQUE
# ============================================================

def run_classique(transactions, min_support, min_confidence):
    n = len(transactions)
    all_fi = {}
    current = get_frequent_1_itemsets(transactions, min_support)
    all_fi.update(current)
    k = 2
    while current:
        candidates = generate_candidates(current, k)
        counts = defaultdict(int)
        for t in transactions:
            ts = set(t)
            for c in candidates:
                if c.issubset(ts):
                    counts[c] += 1
        current = {it: cnt / n for it, cnt in counts.items() if cnt / n >= min_support}
        if not current:
            break
        all_fi.update(current)
        k += 1
    rules = generate_rules(all_fi, min_confidence)
    return all_fi, rules, min_support


# ============================================================
#  VERSION 2 — DYNAMIC MINSUP Q1/Q2
# ============================================================

def _dyn_minsup_weighted(transactions):
    item_counts = defaultdict(int)
    for t in transactions:
        for item in t:
            item_counts[item] += 1
    if not item_counts:
        return 0.01
    counts = np.array(list(item_counts.values()))
    Q1 = np.percentile(counts, 25)
    Q2 = np.percentile(counts, 50)
    minsup = (Q1 + Q2) / 2.0 / len(transactions)
    return max(0.01, min(0.5, minsup))


def _dyn_minsup_current(frequent_itemsets, transactions):
    if not frequent_itemsets:
        return 0.01
    supports = [calculate_support(it, transactions) for it in frequent_itemsets]
    Q1 = np.percentile(supports, 25)
    Q2 = np.percentile(supports, 50)
    return max(0.01, (Q1 + Q2) / 2.0)


def run_dynamic_minsup(transactions, min_confidence):
    n = len(transactions)
    all_fi = {}
    min_support = _dyn_minsup_weighted(transactions)
    current = get_frequent_1_itemsets(transactions, min_support)
    all_fi.update(current)
    k = 2
    while current:
        cur_ms = _dyn_minsup_current(list(current.keys()), transactions)
        candidates = generate_candidates(current, k)
        if not candidates:
            break
        counts = defaultdict(int)
        for t in transactions:
            ts = set(t)
            for c in candidates:
                if c.issubset(ts):
                    counts[c] += 1
        current = {it: cnt / n for it, cnt in counts.items() if cnt / n >= cur_ms}
        if not current:
            break
        all_fi.update(current)
        k += 1
    rules = generate_rules(all_fi, min_confidence)
    return all_fi, rules, min_support


# ============================================================
#  VERSION 3 — DYNAMIC MINSUP 2/sqrt(N)
# ============================================================

def run_dynamic_sqrtn(transactions, min_confidence):
    n = len(transactions)
    min_support = max(0.01, 2 / math.sqrt(n))
    all_fi = {}
    current = get_frequent_1_itemsets(transactions, min_support)
    all_fi.update(current)
    k = 2
    while current:
        candidates = generate_candidates(current, k)
        if not candidates:
            break
        counts = defaultdict(int)
        for t in transactions:
            ts = set(t)
            for c in candidates:
                if c.issubset(ts):
                    counts[c] += 1
        current = {it: cnt / n for it, cnt in counts.items() if cnt / n >= min_support}
        if not current:
            break
        all_fi.update(current)
        k += 1
    rules = generate_rules(all_fi, min_confidence)
    return all_fi, rules, min_support


# ============================================================
#  VERSION 4 — DYNAMIC IQR + LIFT
# ============================================================

def _dyn_minsup_iqr(support_values, coeff_iqr=0.3, coeff_std=0.05):
    if not support_values:
        return 0.01
    arr = np.array(support_values)
    q1 = np.percentile(arr, 25)
    q3 = np.percentile(arr, 75)
    iqr = q3 - q1
    minsup = np.median(arr) + coeff_iqr * iqr + coeff_std * np.std(arr)
    return max(0.01, min(0.9, minsup))


def run_dynamic_iqr_lift(transactions, min_confidence, min_lift=1.2):
    n = len(transactions)
    all_fi = {}
    counts_1 = defaultdict(int)
    for t in transactions:
        for item in t:
            counts_1[frozenset([item])] += 1
    supports_1 = [c / n for c in counts_1.values()]
    min_support = _dyn_minsup_iqr(supports_1)
    current = {it: cnt / n for it, cnt in counts_1.items() if cnt / n >= min_support}
    all_fi.update(current)
    k = 2
    while current:
        candidates = generate_candidates(current, k)
        if not candidates:
            break
        counts = defaultdict(int)
        for t in transactions:
            ts = set(t)
            for c in candidates:
                if c.issubset(ts):
                    counts[c] += 1
        cand_supports = [cnt / n for cnt in counts.values()]
        if not cand_supports:
            break
        min_support = _dyn_minsup_iqr(cand_supports)
        current = {it: cnt / n for it, cnt in counts.items() if cnt / n >= min_support}
        if not current:
            break
        all_fi.update(current)
        k += 1
    rules = generate_rules(all_fi, min_confidence, min_lift)
    return all_fi, rules, min_support


# ============================================================
#  VERSION 5 — DIC AUTO M
# ============================================================

def _compute_M(transactions):
    n = len(transactions)
    cpu = os.cpu_count() or 2
    avg_len = sum(len(t) for t in transactions) / n if n > 0 else 1
    alpha = 100
    estimated = int(n / (alpha * avg_len))
    return max(2, min(cpu, estimated))


def run_dic_auto_M(transactions, min_support, min_confidence):
    n = len(transactions)
    M = _compute_M(transactions)
    all_fi = {}
    current = get_frequent_1_itemsets(transactions, min_support)
    all_fi.update(current)
    k = 2
    interval_size = max(1, n // M)
    while current:
        candidates = generate_candidates(current.keys(), k)
        if not candidates:
            break
        cand_counts = defaultdict(int)
        active = set(candidates)
        discovered = set()
        for idx in range(M):
            start = idx * interval_size
            end = n if idx == M - 1 else min((idx + 1) * interval_size, n)
            for t in transactions[start:end]:
                ts = set(t)
                for c in list(active):
                    if c.issubset(ts):
                        cand_counts[c] += 1
            newly = set()
            for c in list(active):
                if cand_counts[c] / n >= min_support and c not in discovered:
                    newly.add(c)
                    discovered.add(c)
            if newly:
                possible = generate_candidates(discovered.union(current.keys()), k + 1)
                for nc in possible:
                    if nc not in active and nc not in all_fi:
                        if all_subsets_frequent(nc, discovered.union(current.keys())):
                            active.add(nc)
        current = {
            c: cand_counts[c] / n
            for c in discovered
            if len(c) == k and cand_counts[c] / n >= min_support
        }
        if not current:
            break
        all_fi.update(current)
        k += 1
    rules = generate_rules(all_fi, min_confidence)
    return all_fi, rules, min_support


# ============================================================
#  VERSION 6 — DIC + sqrtN + LIFT
# ============================================================

def run_dic_sqrtn_lift(transactions, min_confidence, min_lift=1.5):
    n = len(transactions)
    min_support = max(0.01, 2 / math.sqrt(n))
    M = max(2, min(os.cpu_count() or 2, int(n / (10_000 * (sum(len(t) for t in transactions) / n)))))
    M = max(2, M)
    all_fi = {}
    current = get_frequent_1_itemsets(transactions, min_support)
    all_fi.update(current)
    k = 2
    interval_size = max(1, n // M)
    while current:
        candidates = generate_candidates(current.keys(), k)
        if not candidates:
            break
        cand_counts = defaultdict(int)
        active = set(candidates)
        discovered = set()
        for idx in range(M):
            start = idx * interval_size
            end = n if idx == M - 1 else min((idx + 1) * interval_size, n)
            for t in transactions[start:end]:
                ts = set(t)
                for c in list(active):
                    if c.issubset(ts):
                        cand_counts[c] += 1
            newly = set()
            for c in list(active):
                if cand_counts[c] / n >= min_support and c not in discovered:
                    newly.add(c)
                    discovered.add(c)
            if newly:
                possible = generate_candidates(discovered.union(current.keys()), k + 1)
                for nc in possible:
                    if nc not in active and nc not in all_fi:
                        if all_subsets_frequent(nc, discovered.union(current.keys())):
                            active.add(nc)
        current = {
            c: cand_counts[c] / n
            for c in discovered
            if len(c) == k and cand_counts[c] / n >= min_support
        }
        if not current:
            break
        all_fi.update(current)
        k += 1
    rules = generate_rules(all_fi, min_confidence, min_lift)
    return all_fi, rules, min_support


# ============================================================
#  VERSION 7 — PARALLEL BLOCK PROCESSING (PBP)
# ============================================================

def _count_support_block(args):
    block, candidates = args
    local_counts = defaultdict(int)
    for transaction in block:
        ts = set(transaction)
        for cand in candidates:
            if cand.issubset(ts):
                local_counts[cand] += 1
    return dict(local_counts)


def _merge_counts(counts_list):
    global_counts = defaultdict(int)
    for counts in counts_list:
        for item, count in counts.items():
            global_counts[item] += count
    return global_counts


def _split_dataset(dataset, k):
    chunk_size = math.ceil(len(dataset) / k)
    return [dataset[i:i + chunk_size] for i in range(0, len(dataset), chunk_size)]


def run_pbp(transactions, min_support, min_confidence):
    """
    Parallel Block Processing (PBP) :
    Le dataset est decoupé en K blocs (K = nbCPU x 2),
    le comptage des candidats est parallélisé par bloc via multiprocessing.
    """
    n = len(transactions)
    all_fi = {}

    nb_cpu = cpu_count()
    K      = nb_cpu * 2
    blocks = _split_dataset(transactions, K)

    current = get_frequent_1_itemsets(transactions, min_support)
    all_fi.update(current)
    k = 2

    while current:
        candidates = generate_candidates(current, k)
        if not candidates:
            break

        args = [(block, candidates) for block in blocks]
        try:
            with Pool(nb_cpu) as pool:
                results = pool.map(_count_support_block, args)
        except Exception:
            results = [_count_support_block(a) for a in args]

        current_counts = _merge_counts(results)

        current = {
            it: cnt / n
            for it, cnt in current_counts.items()
            if cnt / n >= min_support
        }
        if not current:
            break
        all_fi.update(current)
        k += 1

    rules = generate_rules(all_fi, min_confidence)
    return all_fi, rules, min_support


# ============================================================
#  VERSION 8 — ULTIMATE (PBP + DIC + sqrtN + IQR + lift)
# ============================================================

def _compute_minsup_sqrtn(n):
    return max(0.01, 2 / math.sqrt(n))

def _compute_minsup_iqr(support_values, coeff_iqr=0.3, coeff_std=0.05):
    if not support_values:
        return 0.01
    arr = np.array(support_values)
    q1  = np.percentile(arr, 25)
    q3  = np.percentile(arr, 75)
    iqr = q3 - q1
    minsup = np.median(arr) + coeff_iqr * iqr + coeff_std * np.std(arr)
    return max(0.01, min(0.9, minsup))

def _split_block_ultimate(block, k):
    chunk = math.ceil(len(block) / k) if k > 0 else len(block)
    return [block[i:i + chunk] for i in range(0, len(block), chunk)]

def _count_subblock_ultimate(args):
    subblock, candidates = args
    local_counts = defaultdict(int)
    for transaction in subblock:
        ts = set(transaction)
        for cand in candidates:
            if cand.issubset(ts):
                local_counts[cand] += 1
    return dict(local_counts)

def _merge_ultimate(counts_list):
    global_counts = defaultdict(int)
    for counts in counts_list:
        for item, count in counts.items():
            global_counts[item] += count
    return global_counts

def run_ultimate(transactions, min_confidence, min_lift=1.5):
    """
    Version Ultimate : PBP + DIC + sqrtN + IQR + lift
    [sqrtN]  minsup initial = max(0.01, 2/√N)
    [IQR]    recalcul minsup à chaque niveau k
    [DIC]    parcours séquentiel par M blocs automatiques
    [PBP]    comptage parallèle à l'intérieur de chaque bloc
    [lift]   filtre lift >= min_lift sur les règles finales
    """
    n      = len(transactions)
    nb_cpu = cpu_count() or 2

    # sqrtN — minsup initial
    min_support = _compute_minsup_sqrtn(n)

    # DIC — M automatique
    avg_len = sum(len(t) for t in transactions) / n if n > 0 else 1
    M = max(2, min(nb_cpu, int(n / (100 * avg_len))))

    # PBP — K sous-blocs par bloc DIC
    K_pbp = nb_cpu * 2

    all_fi      = {}
    interval_sz = max(1, n // M)

    current = get_frequent_1_itemsets(transactions, min_support)
    all_fi.update(current)
    k = 2

    while current:
        # IQR — recalcul minsup au niveau k
        minsup_k = _compute_minsup_iqr(list(current.values()))

        candidates = generate_candidates(current.keys(), k)
        if not candidates:
            break

        cand_counts = defaultdict(int)
        active      = set(candidates)
        discovered  = set()

        # DIC — parcours séquentiel des blocs
        for idx in range(M):
            start = idx * interval_sz
            end   = n if idx == M - 1 else min((idx + 1) * interval_sz, n)
            bloc  = transactions[start:end]

            # PBP — comptage parallèle à l'intérieur du bloc
            subblocks = _split_block_ultimate(bloc, K_pbp)
            args = [(sb, active) for sb in subblocks if sb]
            try:
                with Pool(nb_cpu) as pool:
                    local_results = pool.map(_count_subblock_ultimate, args)
            except Exception:
                local_results = [_count_subblock_ultimate(a) for a in args]

            bloc_counts = _merge_ultimate(local_results)
            for cand, cnt in bloc_counts.items():
                cand_counts[cand] += cnt

            # DIC — détection dynamique des fréquents
            newly = set()
            for cand in list(active):
                if cand_counts[cand] / n >= minsup_k and cand not in discovered:
                    newly.add(cand)
                    discovered.add(cand)

            # DIC — extension immédiate des candidats k+1
            if newly:
                possible = generate_candidates(discovered.union(current.keys()), k + 1)
                for nc in possible:
                    if nc not in active and nc not in all_fi:
                        if all_subsets_frequent(nc, discovered.union(current.keys())):
                            active.add(nc)

        current = {
            c: cand_counts[c] / n
            for c in discovered
            if len(c) == k and cand_counts[c] / n >= minsup_k
        }
        if not current:
            break

        all_fi.update(current)
        k += 1

    # lift — filtre final sur les règles
    rules = generate_rules(all_fi, min_confidence, min_lift)
    return all_fi, rules, min_support


# ============================================================
#  MOTEUR DE COMPARAISON
# ============================================================

def run_all_versions(transactions, min_confidence=0.8, min_support_fixed=0.1):
    """
    Exécute les 8 versions et retourne un dictionnaire de résultats.
    """

    versions = {}

    configs = [
        ("classique",             lambda: run_classique(transactions, min_support_fixed, min_confidence)),
        ("dynamic_minsup",        lambda: run_dynamic_minsup(transactions, min_confidence)),
        ("dynamic_sqrtn",         lambda: run_dynamic_sqrtn(transactions, min_confidence)),
        ("dynamic_iqr_lift",      lambda: run_dynamic_iqr_lift(transactions, min_confidence)),
        ("dic_auto_M",            lambda: run_dic_auto_M(transactions, min_support_fixed, min_confidence)),
        ("dic_sqrtn_lift",        lambda: run_dic_sqrtn_lift(transactions, min_confidence)),
        ("pbp",                   lambda: run_pbp(transactions, min_support_fixed, min_confidence)),
        ("ultimate",              lambda: run_ultimate(transactions, min_confidence)),
    ]

    print("\n" + "=" * 60)
    print("   COMPARAISON DES VERSIONS APRIORI")
    print("=" * 60)

    for name, func in configs:
        print(f"\n▶  Exécution : {name} ...")
        t0 = time.time()
        try:
            result = func()
            elapsed = time.time() - t0
            fi, rules, ms = result
            versions[name] = {
                "nb_itemsets":  len(fi),
                "nb_rules":     len(rules),
                "min_support":  round(ms, 4),
                "exec_time":    round(elapsed, 4),
                "itemsets":     fi,
                "rules":        rules,
            }
            print(f"   ✔  Itemsets: {len(fi)}  |  Règles: {len(rules)}  |  minsup: {ms:.4f}  |  Temps: {elapsed:.4f}s")
        except Exception as e:
            print(f"   ✘  Erreur: {e}")
            versions[name] = None

    return versions


# ============================================================
#  AFFICHAGE CONSOLE DES RÉSULTATS
# ============================================================

def print_comparison_table(versions):
    print("\n" + "=" * 80)
    print(f"{'VERSION':<25} {'MINSUP':>8} {'ITEMSETS':>10} {'RÈGLES':>8} {'TEMPS (s)':>12}")
    print("-" * 80)
    for name, data in versions.items():
        if data:
            print(
                f"{name:<25} "
                f"{data['min_support']:>8.4f} "
                f"{data['nb_itemsets']:>10} "
                f"{data['nb_rules']:>8} "
                f"{data['exec_time']:>12.4f}"
            )
    print("=" * 80)


# ============================================================
#  GRAPHIQUES DE COMPARAISON
# ============================================================

def plot_comparison(versions, output_dir="experiences"):
    os.makedirs(output_dir, exist_ok=True)

    # Palette
    COLORS = {
        "classique":         "#E74C3C",
        "dynamic_minsup":    "#3498DB",
        "dynamic_sqrtn":     "#2ECC71",
        "dynamic_iqr_lift":  "#F39C12",
        "dic_auto_M":        "#9B59B6",
        "dic_sqrtn_lift":    "#1ABC9C",
        "pbp":               "#E91E8C",
        "ultimate":          "#FFD700",
    }

    names  = [n for n, d in versions.items() if d]
    colors = [COLORS.get(n, "#95A5A6") for n in names]

    nb_itemsets = [versions[n]["nb_itemsets"] for n in names]
    nb_rules    = [versions[n]["nb_rules"]    for n in names]
    exec_times  = [versions[n]["exec_time"]   for n in names]
    min_sups    = [versions[n]["min_support"] for n in names]

    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor("#0F1117")
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    title_props = dict(color="white", fontsize=11, fontweight="bold", pad=10)
    ax_bg = "#1A1D27"

    def style_ax(ax):
        ax.set_facecolor(ax_bg)
        ax.tick_params(colors="white", labelsize=8)
        ax.spines["bottom"].set_color("#333")
        ax.spines["left"].set_color("#333")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.label.set_color("white")
        ax.xaxis.label.set_color("white")

    short_names = [n.replace("_", "\n") for n in names]

    # --- Graphe 1 : Itemsets fréquents ---
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(short_names, nb_itemsets, color=colors, edgecolor="#0F1117", linewidth=1.5)
    for bar, val in zip(bars, nb_itemsets):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(nb_itemsets) * 0.01,
                 str(val), ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    ax1.set_title("Nombre d'itemsets fréquents", **title_props)
    ax1.set_ylabel("Itemsets", color="white")
    style_ax(ax1)

    # --- Graphe 2 : Règles d'association ---
    ax2 = fig.add_subplot(gs[0, 1])
    bars2 = ax2.bar(short_names, nb_rules, color=colors, edgecolor="#0F1117", linewidth=1.5)
    for bar, val in zip(bars2, nb_rules):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(nb_rules + [1]) * 0.01,
                 str(val), ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    ax2.set_title("Nombre de règles générées", **title_props)
    ax2.set_ylabel("Règles", color="white")
    style_ax(ax2)

    # --- Graphe 3 : Temps d'exécution ---
    ax3 = fig.add_subplot(gs[0, 2])
    bars3 = ax3.bar(short_names, exec_times, color=colors, edgecolor="#0F1117", linewidth=1.5)
    for bar, val in zip(bars3, exec_times):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(exec_times) * 0.01,
                 f"{val:.3f}", ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    ax3.set_title("Temps d'exécution (secondes)", **title_props)
    ax3.set_ylabel("Secondes", color="white")
    style_ax(ax3)

    # --- Graphe 4 : Support minimum utilisé ---
    ax4 = fig.add_subplot(gs[1, 0])
    bars4 = ax4.bar(short_names, min_sups, color=colors, edgecolor="#0F1117", linewidth=1.5)
    for bar, val in zip(bars4, min_sups):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(min_sups) * 0.01,
                 f"{val:.4f}", ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    ax4.set_title("Support minimum utilisé", **title_props)
    ax4.set_ylabel("minsup", color="white")
    style_ax(ax4)

    # --- Graphe 5 : Scatter Itemsets vs Temps ---
    ax5 = fig.add_subplot(gs[1, 1])
    for i, n in enumerate(names):
        ax5.scatter(exec_times[i], nb_itemsets[i], color=colors[i], s=120, zorder=5,
                    edgecolors="white", linewidths=0.8)
        ax5.annotate(n.replace("_", " "), (exec_times[i], nb_itemsets[i]),
                     textcoords="offset points", xytext=(6, 4),
                     color="white", fontsize=7)
    ax5.set_title("Itemsets vs Temps d'exécution", **title_props)
    ax5.set_xlabel("Temps (s)", color="white")
    ax5.set_ylabel("Nb Itemsets", color="white")
    style_ax(ax5)

    # --- Graphe 6 : Scatter Règles vs minsup ---
    ax6 = fig.add_subplot(gs[1, 2])
    for i, n in enumerate(names):
        ax6.scatter(min_sups[i], nb_rules[i], color=colors[i], s=120, zorder=5,
                    edgecolors="white", linewidths=0.8)
        ax6.annotate(n.replace("_", " "), (min_sups[i], nb_rules[i]),
                     textcoords="offset points", xytext=(6, 4),
                     color="white", fontsize=7)
    ax6.set_title("Règles vs Support minimum", **title_props)
    ax6.set_xlabel("minsup", color="white")
    ax6.set_ylabel("Nb Règles", color="white")
    style_ax(ax6)

    # Titre global
    fig.suptitle(
        "Comparaison des Améliorations de l'Algorithme Apriori",
        color="white", fontsize=16, fontweight="bold", y=0.98
    )

    # Légende
    patches = [mpatches.Patch(color=COLORS.get(n, "#95A5A6"), label=n) for n in names]
    fig.legend(handles=patches, loc="lower center", ncol=len(names),
               facecolor="#1A1D27", edgecolor="#333", labelcolor="white",
               fontsize=8, bbox_to_anchor=(0.5, -0.01))

    path = os.path.join(output_dir, "comparaison_apriori.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n📊  Graphique sauvegardé : {path}")
    return path


# ============================================================
#  SAUVEGARDE CSV
# ============================================================

def save_csv(versions, output_dir="experiences"):
    import csv
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "resultats_comparaison.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["version", "min_support", "nb_itemsets", "nb_rules", "exec_time_sec"])
        for name, data in versions.items():
            if data:
                writer.writerow([
                    name,
                    data["min_support"],
                    data["nb_itemsets"],
                    data["nb_rules"],
                    data["exec_time"],
                ])
    print(f"📄  CSV sauvegardé : {path}")
    return path


# ============================================================
#  RAPPORT TEXTE
# ============================================================

def save_report(versions, output_dir="experiences"):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "rapport_comparaison.txt")

    valid = {n: d for n, d in versions.items() if d}

    # Meilleurs selon chaque critère
    fastest  = min(valid, key=lambda n: valid[n]["exec_time"])
    most_fi  = max(valid, key=lambda n: valid[n]["nb_itemsets"])
    most_r   = max(valid, key=lambda n: valid[n]["nb_rules"])
    lowest_s = min(valid, key=lambda n: valid[n]["min_support"])

    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("  RAPPORT DE COMPARAISON — AMÉLIORATIONS APRIORI\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"{'VERSION':<25} {'MINSUP':>8} {'ITEMSETS':>10} {'RÈGLES':>8} {'TEMPS (s)':>12}\n")
        f.write("-" * 60 + "\n")
        for n, d in valid.items():
            f.write(
                f"{n:<25} {d['min_support']:>8.4f} "
                f"{d['nb_itemsets']:>10} {d['nb_rules']:>8} {d['exec_time']:>12.4f}\n"
            )

        f.write("\n" + "=" * 60 + "\n")
        f.write("  MEILLEURES PERFORMANCES\n")
        f.write("=" * 60 + "\n")
        f.write(f"  ⚡ Version la plus rapide   : {fastest} ({valid[fastest]['exec_time']:.4f} s)\n")
        f.write(f"  📦 Plus d'itemsets fréquents : {most_fi} ({valid[most_fi]['nb_itemsets']})\n")
        f.write(f"  📋 Plus de règles générées  : {most_r} ({valid[most_r]['nb_rules']})\n")
        f.write(f"  🔍 Support le plus bas      : {lowest_s} ({valid[lowest_s]['min_support']:.4f})\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write("  DESCRIPTION DES VERSIONS\n")
        f.write("=" * 60 + "\n")
        descriptions = {
            "classique":        "Apriori standard avec minsup fixe et filtre lift",
            "dynamic_minsup":   "minsup dynamique basé sur Q1/Q2 pondéré (recalculé par niveau)",
            "dynamic_sqrtn":    "minsup dynamique = max(0.01, 2/sqrt(N))",
            "dynamic_iqr_lift": "minsup = médiane + IQR + std, filtre lift>=1.2",
            "dic_auto_M":       "DIC avec M blocs calculé automatiquement (cpu, avg_len)",
            "dic_sqrtn_lift":   "DIC + support sqrtN + filtre lift>=1.5 (combiné)",
            "pbp":              "Parallel Block Processing : comptage parallèle par blocs (K = nbCPU x 2)",
            "ultimate":         "VERSION FINALE : PBP + DIC + sqrtN + IQR + lift>=1.5 (tout combiné)",
        }
        for n, desc in descriptions.items():
            f.write(f"  {n:<25} : {desc}\n")

    print(f"📝  Rapport sauvegardé : {path}")
    return path


# ============================================================
#  MAIN
# ============================================================

if __name__ == "__main__":

    DATASET    = "cleaned_transactions.txt"
    MIN_CONF   = 0.8
    MIN_SUP    = 0.1   # utilisé par les versions à support fixe

    print("\n" + "=" * 60)
    print("  CHARGEMENT DES TRANSACTIONS")
    print("=" * 60)
    data = load_transactions(DATASET)
    print(f"  → {len(data)} transactions chargées depuis '{DATASET}'")

    # Lancement de toutes les versions
    results = run_all_versions(data, min_confidence=MIN_CONF, min_support_fixed=MIN_SUP)

    # Affichage tableau récapitulatif
    print_comparison_table(results)

    # Graphiques
    plot_comparison(results)

    # CSV
    save_csv(results)

    # Rapport texte
    save_report(results)

    print("\n✅  Comparaison terminée. Résultats dans le dossier 'experiences/'")