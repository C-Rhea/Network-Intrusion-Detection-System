import numpy as np
import torch
import os
import pickle
from vae_model import VAE, LightweightVAE

class AnomalyDetector:
    def __init__(self, model_type='baseline', models_dir="models", input_dim=None):
        self.model_type = model_type
        self.models_dir = models_dir
        self.input_dim = input_dim
        self.model = None
        self.threshold = None
        self.scaler = None
        self.device = torch.device("cpu") # Inference on CPU is fine for VAE usually
        
        self.load_model()

    def load_model(self):
        # Load Threshold
        thresh_path = os.path.join(self.models_dir, f"threshold_{self.model_type}.pkl")
        if os.path.exists(thresh_path):
            with open(thresh_path, "rb") as f:
                self.threshold = pickle.load(f)
        else:
            self.threshold = 0.05

        # Load Scaler
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
        
        # Determine Input Dim
        if self.input_dim is None:
            self.input_dim = 122 # Default NSL-KDD
        
        # Build Model
        if self.model_type == 'baseline':
            self.model = VAE(self.input_dim)
        else:
            self.model = LightweightVAE(self.input_dim)
            
        weights_path = os.path.join(self.models_dir, f"vae_{self.model_type}.pth")
        if os.path.exists(weights_path):
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
        else:
            print("Warning: Model weights not found.")

    def preprocess(self, data):
        if self.scaler:
            return self.scaler.transform(data)
        return data

    def predict(self, window):
        """
        window: numpy array (batch_size, n_features)
        """
        # Preprocess if incoming is raw? No, simulator usually sends preprocessed or we do it here.
        # Assuming window is already scaled if it came from the generator that used scaled data.
        
        tensor_window = torch.Tensor(window).to(self.device)
        
        with torch.no_grad():
            recon, _, _ = self.model(tensor_window)
            
        # MSE
        mse = torch.mean((tensor_window - recon) ** 2, dim=1).cpu().numpy()
        
        avg_error = np.mean(mse)
        is_anomaly = avg_error > self.threshold
        
        return {
            "error": avg_error,
            "is_anomaly": bool(is_anomaly),
            "threshold": self.threshold
        }
