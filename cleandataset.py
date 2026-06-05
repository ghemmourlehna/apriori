import pandas as pd

def clean_and_prepare_dataset(file_path):
    # 1. Définition des noms de colonnes (Structure officielle NSL-KDD)
    columns = [
        "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", 
        "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", 
        "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root", 
        "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", 
        "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate", 
        "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate", 
        "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count", 
        "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate", 
        "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate", 
        "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty_score"
    ]

    print("Chargement du fichier...")
    # 2. Lecture du CSV sans en-tête
    df = pd.read_csv(file_path, header=None, names=columns)

    # 3. Sélection des colonnes stratégiques pour Apriori (Catégorielles)
    # On évite les colonnes numériques continues qui feraient planter l'algorithme
    features_to_keep = ['protocol_type', 'service', 'flag', 'label']
    df_clean = df[features_to_keep].copy()

    print(f"Dataset chargée : {len(df_clean)} lignes.")

    # 4. Transformation en format Transactionnel
    # On préfixe la valeur par le nom de la colonne pour que l'algorithme 
    # ne confonde pas 'tcp' (protocole) avec un éventuel 'tcp' (service)
    transactions = []
    for _, row in df_clean.iterrows():
        transaction = [f"{col}={row[col]}" for col in features_to_keep]
        transactions.append(transaction)

    return transactions, df_clean

# --- EXÉCUTION ---
if __name__ == "__main__":
    # Assure-toi que le fichier est dans le même dossier que ce script
    file_name = "KDDTrain+.csv" 
    
    try:
        data_transactions, data_df = clean_and_prepare_dataset(file_name)
        
        # Affichage d'un exemple pour vérifier
        print("\n--- Exemple de transaction propre ---")
        print(data_transactions[0])
        
        # Sauvegarde facultative en format texte pour ton algo
        with open("cleaned_transactions.txt", "w") as f:
            for t in data_transactions:
                f.write(",".join(t) + "\n")
        
        print("\nFichier 'cleaned_transactions.txt' généré avec succès !")
        
    except FileNotFoundError:
        print(f"Erreur : Le fichier {file_name} est introuvable.")