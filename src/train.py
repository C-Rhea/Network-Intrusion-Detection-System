import torch
import torch.optim as optim
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import TensorDataset
import numpy as np
import os
import pickle
import argparse
from data_loader import DataLoader
from vae_model import VAE, LightweightVAE, loss_function

def train(model_type='baseline', epochs=10, batch_size=32):
    # 1. Load Data
    print("Loading data...")
    loader = DataLoader()
    X_train_normal, X_train_all, X_test, y_train, y_test = loader.load_and_preprocess()
    
    input_dim = X_train_normal.shape[1]
    print(f"Input dimension: {input_dim}")
    print(f"Training on {len(X_train_normal)} normal samples.")

    # Convert to PyTorch tensors
    tensor_x = torch.Tensor(X_train_normal)
    dataset = TensorDataset(tensor_x)
    dataloader = TorchDataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 2. Build Model
    print(f"Building {model_type} VAE...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
         device = torch.device("mps")
    print(f"Using device: {device}")

    if model_type == 'baseline':
        model = VAE(input_dim).to(device)
    else:
        model = LightweightVAE(input_dim).to(device)
        
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # 3. Train
    model.train()
    for epoch in range(epochs):
        train_loss = 0
        for batch_idx, (data,) in enumerate(dataloader):
            data = data.to(device)
            optimizer.zero_grad()
            recon_batch, mu, log_var = model(data)
            loss = loss_function(recon_batch, data, mu, log_var)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
            
        print(f'Epoch: {epoch+1} Average loss: {train_loss / len(dataloader.dataset):.4f}')
    
    # 4. Save Model
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    torch.save(model.state_dict(), os.path.join(models_dir, f"vae_{model_type}.pth"))
    
    # Save Scaler
    with open(os.path.join(models_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(loader.scaler, f)
        
    # 5. Determine Threshold
    print("Calculating threshold...")
    model.eval()
    with torch.no_grad():
        data_full = torch.Tensor(X_train_normal).to(device)
        recon, _, _ = model(data_full)
        # MSE per sample
        mse = torch.mean((data_full - recon) ** 2, dim=1).cpu().numpy()
        threshold = np.percentile(mse, 95)
    
    print(f"Threshold (95th percentile): {threshold}")
    
    with open(os.path.join(models_dir, f"threshold_{model_type}.pkl"), "wb") as f:
        pickle.dump(threshold, f)

    print("Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "lightweight"])
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    
    train(model_type=args.model, epochs=args.epochs)
