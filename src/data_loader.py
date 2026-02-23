import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import os
import requests
import io
import zipfile

# URLs for NSL-KDD dataset
NSL_KDD_URL = "https://github.com/defcom17/NSL_KDD/raw/master/NSL_KDD/"
TRAIN_FILE = "KDDTrain+.txt"
TEST_FILE = "KDDTest+.txt"

# Feature names (based on KDD Cup 99)
COL_NAMES = ["duration","protocol_type","service","flag","src_bytes",
    "dst_bytes","land","wrong_fragment","urgent","hot","num_failed_logins",
    "logged_in","num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty_level"]

# Nominal features for One-Hot Encoding
CAT_COLS = ["protocol_type", "service", "flag"]

class DataLoader:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.train_path = os.path.join(data_dir, "KDDTrain+.csv") # Saving as CSV after download
        self.test_path = os.path.join(data_dir, "KDDTest+.csv")
        self.scaler = MinMaxScaler()
        self.encoders = {} # Store encoders for each categorical column
        
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)

    def download_data(self):
        """Downloads NSL-KDD dataset if not present."""
        # This function acts as a helper to get data if missing.
        # Direct download logic might be fragile, so we check existence first.
        # For this setup, we will mock the download or try to fetch from a stable repo if possible.
        # The URLs defined above are just placeholders or examples.
        # A more robust way is to use a direct raw link if available.
        
        # Using a known mirror for NSL-KDD (e.g., from github)
        base_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
        
        for filename in [TRAIN_FILE, TEST_FILE]:
            local_path = os.path.join(self.data_dir, filename)
            if not os.path.exists(local_path):
                print(f"Downloading {filename}...")
                try:
                    r = requests.get(base_url + filename)
                    if r.status_code == 200:
                        with open(local_path, 'wb') as f:
                            f.write(r.content)
                        print(f"Downloaded {filename}")
                    else:
                        print(f"Failed to download {filename} (Status: {r.status_code})")
                except Exception as e:
                    print(f"Error downloading {filename}: {e}")
            else:
                print(f"{filename} already exists.")

    def load_and_preprocess(self):
        """
        Loads user data, fits scaler on normal traffic, and returns processed arrays.
        """
        train_raw_path = os.path.join(self.data_dir, TRAIN_FILE)
        test_raw_path = os.path.join(self.data_dir, TEST_FILE)
        
        # Ensure data is present
        if not os.path.exists(train_raw_path):
            self.download_data()

        # Load Data
        df_train = pd.read_csv(train_raw_path, names=COL_NAMES, index_col=None)
        df_test = pd.read_csv(test_raw_path, names=COL_NAMES, index_col=None)

        # 1. Separate "Normal" from "Anomaly" for training
        # We only train on 'normal' class.
        # But we need to preprocess the entire dataset first to ensure consistent encoding/scaling.
        
        # Combine temporary for consistent OneHotEncoding
        df_train['source'] = 'train'
        df_test['source'] = 'test'
        df_all = pd.concat([df_train, df_test], axis=0)

        # Drop label and difficulty_level for feature processing
        labels = df_all['label'].copy()
        
        # 2. Categorical Encoding
        # We'll use pd.get_dummies for simplicity or sklearn OneHotEncoder.
        # Let's use get_dummies to handle all potential categories seen in train+test.
        df_all_encoded = pd.get_dummies(df_all, columns=CAT_COLS)
        
        # 3. Numerical Scaling
        # Identify numerical columns (all columns except 'source' and the one-hot ones)
        # Note: 'label' and 'difficulty_level' were in COL_NAMES
        cols_to_drop = ['label', 'difficulty_level', 'source']
        if 'difficulty_level' in df_all_encoded.columns:
            df_all_encoded.drop(columns=['difficulty_level'], inplace=True)
        
        # Separate features from labels
        X = df_all_encoded.drop(columns=['label', 'source'])
        
        # Fit Scaler on TRAIN data only to avoid leakage
        train_mask = df_all['source'] == 'train'
        test_mask = df_all['source'] == 'test'
        
        X_train = X[train_mask]
        X_test = X[test_mask]
        
        self.scaler.fit(X_train)
        
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame to keep track of indices if needed, or just return arrays
        # We need labels to filter "normal" for training
        y_train = labels[train_mask]
        y_test = labels[test_mask]
        
        # Filter Normal Training Data
        # 'normal' is the label for normal traffic in NSL-KDD
        X_train_normal = X_train_scaled[y_train == 'normal']
        
        return X_train_normal, X_train_scaled, X_test_scaled, y_train, y_test

    def get_sliding_window_generator(self, data, window_size=50, stride=10, batch_size=32):
        """
        Yields batches of sliding windows.
        
        Args:
            data: Numpy array of shape (N_samples, n_features)
            window_size: Number of time steps per window
            stride: Step size
            batch_size: Number of windows to yield at once
            
        Yields:
             Batch of shape (batch_size, window_size, n_features)
        """
        windows = []
        for i in range(0, len(data) - window_size, stride):
            window = data[i : i + window_size]
            windows.append(window)
            
            if len(windows) == batch_size:
                yield np.array(windows)
                windows = []
        
        if windows:
            yield np.array(windows)

if __name__ == "__main__":
    loader = DataLoader()
    loader.download_data()
    X_normal, X_train_all, X_test, y_train, y_test = loader.load_and_preprocess()
    print(f"Normal Train Shape: {X_normal.shape}")
    print(f"Test Shape: {X_test.shape}")
