# Improved Apriori Algorithm for Association Rule Mining

## Overview

This project focuses on improving the classical **Apriori algorithm** for association rule mining.

Apriori is widely used to discover frequent itemsets and association rules in transactional datasets. However, the classical version suffers from several limitations, especially when applied to large-scale datasets. These limitations include excessive candidate generation, multiple database scans, manual minimum support selection, and the generation of less relevant rules.

To address these issues, this project implements and compares several improved versions of Apriori, including:

* **Dynamic Itemset Counting (DIC)**
* **Dynamic Minimum Support using 2/√N**
* **Dynamic Minimum Support based on Median, IQR, and Standard Deviation**
* **Dynamic Minimum Support using (Q1 + Q2) / 2**
* **A combined version: DIC + Dynamic MinSup + Lift Filtering**

The final selected improvement combines **DIC**, **Dynamic MinSup using 2/√N**, and a **Lift filter ≥ 1.5**.

---

## Problem Statement

The classical Apriori algorithm is simple and effective for small datasets, but it becomes inefficient when dealing with large transactional databases.

The main limitations are:

* Generation of a large number of candidate itemsets
* High memory consumption
* Multiple scans of the database
* Manual choice of the minimum support threshold
* Poor performance on large datasets
* Generation of noisy or less relevant association rules

This project aims to improve Apriori by making it more adaptive, efficient, and relevant for real-world datasets.

---

## Objectives

The main objectives of this project are:

* Analyze the limitations of the classical Apriori algorithm
* Implement multiple improved versions of Apriori
* Reduce the number of full database scans
* Automatically adapt the minimum support threshold
* Improve the relevance of generated association rules
* Compare the classical and improved versions on the same dataset
* Select the best global improvement based on execution time, number of itemsets, number of rules, and rule relevance

---

## Dataset

The experiments were conducted on the **KDDTrain+ dataset**, derived from the KDD Cup 1999 intrusion detection benchmark.

This dataset is commonly used in network intrusion detection and contains network connections labeled either as normal traffic or as a specific type of attack.

### Dataset Characteristics

* **Dataset name:** KDDTrain+
* **Domain:** Network intrusion detection
* **Number of connections:** 125,972
* **Number of attributes:** 43
* **Task:** Association rule mining on network connection transactions

### Main Traffic Categories

| Traffic Type  | Description                      |
| ------------- | -------------------------------- |
| normal        | Legitimate network traffic       |
| neptune       | Denial-of-service attack         |
| satan         | Probing attack                   |
| ipsweep       | Network scanning attack          |
| portsweep     | Port scanning attack             |
| smurf         | Denial-of-service attack         |
| nmap          | Network mapping attack           |
| other attacks | Other malicious connection types |

---

## Data Transformation

To apply the Apriori algorithm, each network connection was transformed into a transaction.

Only categorical attributes were kept, such as:

* Protocol type: `tcp`, `udp`, `icmp`
* Service: `http`, `ftp`, `smtp`, etc.
* Connection flag: `SF`, `S0`, `REJ`, etc.
* Label: `normal`, `neptune`, `satan`, etc.

Each line of the processed file represents one transaction.

Example:

```text
protocol_type=tcp, service=http, flag=SF, label=normal
```

---

## Classical Apriori Algorithm

The classical Apriori algorithm works by generating candidate itemsets level by level.

It follows the principle:

> If an itemset is frequent, then all its subsets must also be frequent.

However, the classical version requires:

* A manually defined minimum support
* Several complete scans of the database
* A large number of candidate generations

In this project, the classical Apriori version was used as a baseline for comparison.

---

## Implemented Improvements

### 1. Dynamic Itemset Counting (DIC)

Dynamic Itemset Counting improves Apriori by dividing the database into blocks instead of scanning the entire database for each itemset level.

After each block:

* Candidate itemsets are updated
* Itemsets that become frequent can be detected earlier
* New supersets can be introduced dynamically

This reduces the number of complete database scans and makes the algorithm more efficient.

---

### 2. Dynamic Minimum Support using 2/√N

Instead of manually choosing a fixed minimum support, this version calculates the threshold automatically using the dataset size:

```text
min_support = 2 / √N
```

Where:

* `N` is the number of transactions

This strategy allows the algorithm to adapt to the dataset size.

For larger datasets, the minimum support becomes smaller, which helps detect rare but potentially meaningful patterns.

---

### 3. Dynamic MinSup using Median + IQR + Standard Deviation

This version computes the minimum support using statistical information from the observed support distribution.

It combines:

* Median
* Interquartile Range
* Standard deviation

A lift filter is also applied to keep only meaningful rules.

This version aims to produce rules that are not only frequent but also statistically relevant.

---

### 4. Dynamic MinSup using (Q1 + Q2) / 2

This version calculates the minimum support using:

```text
min_support = (Q1 + Q2) / 2
```

Where:

* `Q1` is the first quartile
* `Q2` is the median

This method provides a more balanced support threshold by considering both frequent and less frequent items.

---

### 5. Combined Version: DIC + 2/√N + Lift

The final improved version combines three techniques:

* **DIC** to reduce database scans
* **Dynamic MinSup using 2/√N** to avoid manual threshold selection
* **Lift filtering ≥ 1.5** to keep only relevant association rules

This version was selected as the best global improvement.

---

## Association Rule Metrics

The generated rules are evaluated using three main metrics:

### Support

Support measures how frequently an itemset appears in the dataset.

```text
support(A → B) = frequency(A ∪ B) / total transactions
```

### Confidence

Confidence measures how often the rule is correct when the antecedent appears.

```text
confidence(A → B) = support(A ∪ B) / support(A)
```

### Lift

Lift measures the strength of the association between the antecedent and the consequent.

```text
lift(A → B) = confidence(A → B) / support(B)
```

A lift greater than 1 means that the antecedent and consequent are positively correlated.

In the final version, only rules with:

```text
lift ≥ 1.5
```

are retained.

---

## Experimental Setup

All versions were tested on the same dataset using the same main parameters, except for the improved mechanism being evaluated.

### Fixed Parameter

```text
min_confidence = 0.8
```

### Compared Versions

| Version              | Description                                        |
| -------------------- | -------------------------------------------------- |
| Classical Apriori    | Fixed MinSup and standard database scans           |
| DIC                  | Dynamic Itemset Counting with block-based scanning |
| Dynamic MinSup 2/√N  | Automatic support based on dataset size            |
| Dynamic IQR + Lift   | Statistical support threshold and lift filtering   |
| Dynamic MinSup Q1/Q2 | Threshold based on quartiles                       |
| Combined Version     | DIC + 2/√N + Lift ≥ 1.5                            |

---

## Results Summary

The comparison showed that:

* The classical version and DIC produce the same number of itemsets and rules.
* DIC does not change the final results; it improves the way the database is scanned.
* Dynamic MinSup versions generate more itemsets and more rules because their threshold is more adaptive.
* Dynamic MinSup using `2/√N` produces the largest number of discovered patterns.
* The IQR + Lift version is more selective and focuses on rule relevance.
* The combined version provides the best balance between efficiency, adaptability, and rule quality.

---

## Final Selected Improvement

The selected improvement is:

```text
DIC + Dynamic MinSup using 2/√N + Lift ≥ 1.5
```

This version was chosen because it addresses the three main weaknesses of classical Apriori:

| Classical Apriori Limitation | Improvement Used         |
| ---------------------------- | ------------------------ |
| Multiple database scans      | Dynamic Itemset Counting |
| Manual MinSup selection      | Dynamic MinSup 2/√N      |
| Noisy or weak rules          | Lift filtering ≥ 1.5     |

---

## Project Structure

```text
improved-apriori/
│
├── data/
│   └── cleaned_transactions.txt
│
├── src/
│   ├── classical_apriori.py
│   ├── dic_apriori.py
│   ├── dynamic_minsup.py
│   ├── dynamic_iqr_lift.py
│   ├── combined_apriori.py
│   └── comparison.py
│
├── results/
│   ├── results_comparison.csv
│   └── comparison_chart.png
│
├── report/
│   └── Apriori_TP.pdf
│
├── README.md
└── requirements.txt
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/improved-apriori.git
cd improved-apriori
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

On Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Requirements

The project mainly uses:

```text
python
pandas
numpy
matplotlib
mlxtend
```

---

## How to Run

### Run the classical Apriori version

```bash
python src/classical_apriori.py
```

### Run the DIC version

```bash
python src/dic_apriori.py
```

### Run the dynamic MinSup version

```bash
python src/dynamic_minsup.py
```

### Run the combined improved version

```bash
python src/combined_apriori.py
```

### Generate comparison results

```bash
python src/comparison.py
```

---

## Output

The project generates:

* Frequent itemsets
* Association rules
* Execution time comparison
* Number of generated itemsets
* Number of generated rules
* Comparison graph between all versions

Example output files:

```text
results_comparison.csv
comparison_chart.png
```

---

## Key Findings

The main findings of this project are:

* Classical Apriori is simple but inefficient on large datasets.
* DIC improves database scanning without changing the final frequent itemsets.
* Dynamic MinSup removes the need for manual threshold selection.
* Lower support thresholds can discover more patterns but increase execution time.
* Lift filtering improves the relevance of the generated rules.
* The combined approach provides the best overall improvement.

---

## Future Improvements

Possible improvements include:

* Testing the algorithm on larger transactional datasets
* Adding FP-Growth as another comparison baseline
* Optimizing memory usage during candidate generation
* Adding parallel processing for faster execution
* Building a simple interface to visualize generated rules
* Applying the improved Apriori algorithm to cybersecurity alert analysis

---

## Academic Context

This project was developed as part of a **Data Mining** practical assignment in **Master 1 Visual Computing**.

---


---

## License

This project is intended for academic and research purposes.
