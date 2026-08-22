import os
import urllib.request
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty_level'
]

# Map specific attacks to five main classes
ATTACK_MAP = {
    'normal': 'Normal',
    
    # DoS
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS', 'smurf': 'DoS', 
    'teardrop': 'DoS', 'mailbomb': 'DoS', 'processtable': 'DoS', 'udpstorm': 'DoS', 
    'apache2': 'DoS', 'worm': 'DoS',
    
    # Probe
    'satan': 'Probe', 'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe', 
    'mscan': 'Probe', 'saint': 'Probe',
    
    # R2L
    'guess_passwd': 'R2L', 'ftp_write': 'R2L', 'impl_of_key': 'R2L', 'phf': 'R2L', 
    'spy': 'R2L', 'warezclient': 'R2L', 'warezmaster': 'R2L', 'sendmail': 'R2L', 
    'named': 'R2L', 'snmpgetattack': 'R2L', 'snmpguess': 'R2L', 'xlock': 'R2L', 
    'xsnoop': 'R2L', 'multihop': 'R2L', 'httptunnel': 'R2L',
    
    # U2R
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R', 'rootkit': 'U2R', 
    'sqlattack': 'U2R', 'xterm': 'U2R', 'ps': 'U2R'
}

LABEL_TO_ID = {'Normal': 0, 'DoS': 1, 'Probe': 2, 'R2L': 3, 'U2R': 4}
ID_TO_LABEL = {0: 'Normal', 1: 'DoS', 2: 'Probe', 3: 'R2L', 4: 'U2R'}

def map_label(label):
    cleaned = str(label).strip().lower()
    return LABEL_TO_ID.get(ATTACK_MAP.get(cleaned, 'Normal'), 0) # Fallback to Normal if unexpected

def load_and_preprocess_data(data_dir):
    train_path = os.path.join(data_dir, "KDDTrain+.txt")
    test_path = os.path.join(data_dir, "KDDTest+.txt")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("NSL-KDD dataset files not found. Run download_data.py first.")
    
    train_df = pd.read_csv(train_path, header=None, names=COLUMNS)
    test_df = pd.read_csv(test_path, header=None, names=COLUMNS)
    
    # Extract labels
    y_train = train_df['label'].apply(map_label).values
    y_test = test_df['label'].apply(map_label).values
    
    # Extract raw service values for GCN graph adjacency construction
    train_services = train_df['service'].values
    test_services = test_df['service'].values
    
    # Drop labels and difficulty level
    X_train_raw = train_df.drop(columns=['label', 'difficulty_level'])
    X_test_raw = test_df.drop(columns=['label', 'difficulty_level'])
    
    categorical_cols = ['protocol_type', 'service', 'flag']
    numeric_cols = [c for c in X_train_raw.columns if c not in categorical_cols]
    
    # One-hot encode categorical features
    # Fit on union to prevent category mismatch
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    encoder.fit(pd.concat([X_train_raw[categorical_cols], X_test_raw[categorical_cols]]))
    
    encoded_train = encoder.transform(X_train_raw[categorical_cols])
    encoded_test = encoder.transform(X_test_raw[categorical_cols])
    
    encoded_cols = encoder.get_feature_names_out(categorical_cols)
    
    # Scale numeric features
    scaler = StandardScaler()
    scaler.fit(X_train_raw[numeric_cols])
    
    scaled_train = scaler.transform(X_train_raw[numeric_cols])
    scaled_test = scaler.transform(X_test_raw[numeric_cols])
    
    # Combine back
    X_train = np.hstack([scaled_train, encoded_train])
    X_test = np.hstack([scaled_test, encoded_test])
    
    feature_names = numeric_cols + list(encoded_cols)
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'train_services': train_services,
        'test_services': test_services,
        'feature_names': feature_names
    }

def create_lstm_sequences(X, y, time_steps=10):
    """
    Creates sequences from tabular data using a sliding window.
    For index i, sequence is X[i-time_steps+1 : i+1] and label is y[i]
    """
    Xs, ys = [], []
    for i in range(time_steps - 1, len(X)):
        Xs.append(X[i - time_steps + 1 : i + 1])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

def download_cicids2017_subset(dest_path, num_lines=None, rows_per_class=7500):
    url = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
    print(f"Downloading CICIDS2017 subset from {url}...")
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    try:
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response:
            with open(dest_path, 'w', encoding='utf-8', errors='ignore') as f:
                # The PortScan attack block starts late in the capture, so the
                # first N rows are almost entirely BENIGN. Stream the file and
                # keep up to rows_per_class rows per class so the subset is
                # balanced and both classes appear in train and test.
                counts = {0: 0, 1: 0}
                for idx, line in enumerate(response):
                    if num_lines is not None and idx > num_lines:
                        break
                    line = line.decode('utf-8', errors='ignore')
                    if idx == 0:
                        f.write(line)
                        continue
                    label = line.strip().split(',')[-1]
                    cls = 0 if 'benign' in label.lower() else 1
                    if counts[cls] >= rows_per_class:
                        continue
                    counts[cls] += 1
                    f.write(line)
                    if counts[0] >= rows_per_class and counts[1] >= rows_per_class:
                        break
        print(f"Downloaded CICIDS2017 subset successfully! "
              f"(BENIGN={counts[0]}, PortScan={counts[1]})")
    except Exception as e:
        print(f"Error streaming CICIDS2017: {e}")
        raise

def map_label_cic(label):
    cleaned = str(label).strip().lower()
    if 'benign' in cleaned or 'normal' in cleaned:
        return 0
    return 1 # Fallback to attack class 1

def load_and_preprocess_cicids2017(data_dir):
    csv_path = os.path.join(data_dir, "cicids2017_subset.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError("CICIDS2017 dataset file not found. Run download_cicids2017_subset first.")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Clean infs and NaNs
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # Extract labels
    y = df['Label'].apply(map_label_cic).values

    # Drop non-feature columns
    cols_to_drop = ['Flow ID', 'Source IP', 'Destination IP', 'Timestamp', 'Label']
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    X_raw = df.drop(columns=cols_to_drop)

    # Force numeric conversion and drop empty columns
    X_raw = X_raw.apply(pd.to_numeric, errors='coerce')
    X_raw = X_raw.dropna(axis=1)

    feature_names = list(X_raw.columns)

    # Scale numeric features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Stratified random split (fixed seed for reproducibility) so both
    # classes appear in train and test. The previous chronological split
    # left the test set single-class, making accuracy degenerate.
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'feature_names': feature_names
    }


# ---------------------------------------------------------------------------
# UNSW-NB15 Dataset
# ---------------------------------------------------------------------------

# UNSW-NB15 attack category mapping → binary: 0=Normal, 1=Attack
UNSW_ATTACK_CATEGORIES = {
    'Normal': 0,
    'Fuzzers': 1, 'Analysis': 1, 'Backdoors': 1, 'DoS': 1,
    'Exploits': 1, 'Generic': 1, 'Reconnaissance': 1,
    'Shellcode': 1, 'Worms': 1,
}

# Multi-class mapping (9 attack types + Normal = 10 classes)
UNSW_LABEL_TO_ID = {
    'Normal': 0, 'Fuzzers': 1, 'Analysis': 2, 'Backdoors': 3, 'DoS': 4,
    'Exploits': 5, 'Generic': 6, 'Reconnaissance': 7, 'Shellcode': 8, 'Worms': 9,
}
UNSW_ID_TO_LABEL = {v: k for k, v in UNSW_LABEL_TO_ID.items()}

# Canonical 49 UNSW-NB15 features (excluding id cols and label)
UNSW_DROP_COLS = [
    'id', 'srcip', 'dstip', 'sport', 'dsport',
    'Stime', 'Ltime', 'attack_cat', 'Label',
    'label', 'attack cat', 'Attack Cat',   # alternate casings
]

def download_unsw_nb15(data_dir):
    """
    UNSW-NB15 requires registration on the UNSW website and cannot be downloaded
    programmatically. This function prints clear instructions.

    Manual download steps:
    1. Go to: https://research.unsw.edu.au/projects/unsw-nb15-dataset
    2. Download 'UNSW_NB15_training-set.csv' and 'UNSW_NB15_testing-set.csv'
    3. Place both files in the data/ directory of this project.

    Alternatively, the dataset is mirrored on Kaggle:
    https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15
    (download UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv)
    """
    train_path = os.path.join(data_dir, "UNSW_NB15_training-set.csv")
    test_path  = os.path.join(data_dir, "UNSW_NB15_testing-set.csv")
    if os.path.exists(train_path) and os.path.exists(test_path):
        print("UNSW-NB15 dataset files already present.")
        return True
    print(
        "\n[UNSW-NB15] Dataset not found. Please download it manually:\n"
        "  1. Visit https://research.unsw.edu.au/projects/unsw-nb15-dataset\n"
        "     OR Kaggle: https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15\n"
        "  2. Download UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv\n"
        f"  3. Place both files in: {data_dir}\n"
    )
    return False


def load_and_preprocess_unsw_nb15(data_dir, multiclass=False):
    """
    Load and preprocess the UNSW-NB15 dataset.

    Parameters
    ----------
    data_dir   : path to directory containing UNSW_NB15_training-set.csv /
                 UNSW_NB15_testing-set.csv
    multiclass : if True, use 10-class labels (Normal + 9 attack types);
                 if False (default), use binary labels (Normal=0, Attack=1)

    Returns
    -------
    dict with X_train, y_train, X_test, y_test, feature_names, num_classes, label_map
    """
    train_path = os.path.join(data_dir, "UNSW_NB15_training-set.csv")
    test_path  = os.path.join(data_dir, "UNSW_NB15_testing-set.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        available = download_unsw_nb15(data_dir)
        if not available:
            raise FileNotFoundError(
                "UNSW-NB15 files not found. See download instructions above."
            )

    train_df = pd.read_csv(train_path, low_memory=False)
    test_df  = pd.read_csv(test_path,  low_memory=False)

    # Normalise column names
    train_df.columns = train_df.columns.str.strip()
    test_df.columns  = test_df.columns.str.strip()

    # Resolve label column (may be 'attack_cat', 'Label', or 'label')
    def _get_label_col(df):
        for c in ['attack_cat', 'Attack Cat', 'Label', 'label']:
            if c in df.columns:
                return c
        raise KeyError(f"No label column found in UNSW-NB15 file. Columns: {list(df.columns)}")

    def _map_label(val):
        v = str(val).strip()
        if multiclass:
            return UNSW_LABEL_TO_ID.get(v, 0)
        else:
            return UNSW_ATTACK_CATEGORIES.get(v, 1)   # unknown → attack

    train_label_col = _get_label_col(train_df)
    test_label_col  = _get_label_col(test_df)

    y_train = train_df[train_label_col].apply(_map_label).values
    y_test  = test_df[test_label_col].apply(_map_label).values

    # Drop meta / label columns
    drop_train = [c for c in UNSW_DROP_COLS if c in train_df.columns]
    drop_test  = [c for c in UNSW_DROP_COLS if c in test_df.columns]
    X_train_raw = train_df.drop(columns=drop_train)
    X_test_raw  = test_df.drop(columns=drop_test)

    # Identify categorical vs numeric columns
    cat_cols = [c for c in X_train_raw.columns
                if X_train_raw[c].dtype == object or c in ('proto', 'service', 'state')]
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

    # One-hot encode categorical columns
    if cat_cols:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        encoder.fit(pd.concat([X_train_raw[cat_cols], X_test_raw[cat_cols]], ignore_index=True))
        enc_train = encoder.transform(X_train_raw[cat_cols])
        enc_test  = encoder.transform(X_test_raw[cat_cols])
        enc_cols  = list(encoder.get_feature_names_out(cat_cols))
    else:
        enc_train = np.empty((len(X_train_raw), 0))
        enc_test  = np.empty((len(X_test_raw),  0))
        enc_cols  = []

    # Scale numeric columns
    X_train_num = X_train_raw[num_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
    X_test_num  = X_test_raw[num_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values

    # Replace inf
    X_train_num = np.where(np.isinf(X_train_num), 0, X_train_num)
    X_test_num  = np.where(np.isinf(X_test_num),  0, X_test_num)

    scaler = StandardScaler()
    scaler.fit(X_train_num)
    X_train_num = scaler.transform(X_train_num)
    X_test_num  = scaler.transform(X_test_num)

    X_train = np.hstack([X_train_num, enc_train]).astype(np.float32)
    X_test  = np.hstack([X_test_num,  enc_test]).astype(np.float32)
    feature_names = num_cols + enc_cols

    num_classes = 10 if multiclass else 2
    label_map   = UNSW_ID_TO_LABEL if multiclass else {0: 'Normal', 1: 'Attack'}

    print(f"UNSW-NB15 loaded: train={X_train.shape}, test={X_test.shape}, "
          f"classes={'multi(10)' if multiclass else 'binary(2)'}")

    return {
        'X_train':      X_train,
        'y_train':      y_train,
        'X_test':       X_test,
        'y_test':       y_test,
        'feature_names': feature_names,
        'num_classes':  num_classes,
        'label_map':    label_map,
    }
