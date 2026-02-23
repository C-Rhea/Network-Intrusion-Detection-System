import torch
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from vae_model import VAE

def test_deterministic_inference():
    input_dim = 122
    model = VAE(input_dim)
    model.eval() # Set to eval mode
    
    # Create a random input
    x = torch.randn(1, input_dim)
    
    # Run inference twice
    recon1, _, _ = model(x)
    recon2, _, _ = model(x)
    
    # Check if they are equal
    diff = torch.sum(torch.abs(recon1 - recon2)).item()
    
    print(f"Difference between two runs on same input (eval mode): {diff}")
    
    if diff > 1e-6:
        print("FAIL: Model is NOT deterministic in eval mode.")
    else:
        print("PASS: Model is deterministic in eval mode.")

if __name__ == "__main__":
    test_deterministic_inference()
