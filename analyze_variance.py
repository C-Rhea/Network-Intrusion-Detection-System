import numpy as np
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from data_loader import DataLoader
from inference import AnomalyDetector

def analyze_stream_variance():
    # Load data
    loader = DataLoader()
    print("Loading data...")
    _, _, X_test_scaled, _, _ = loader.load_and_preprocess()
    
    # Load model
    print("Loading model...")
    detector = AnomalyDetector(model_type='baseline')
    
    # Simulate sliding window
    print("Simulating stream...")
    errors = []
    
    # Use same params as dashboard: window=50, stride=1
    gen = loader.get_sliding_window_generator(X_test_scaled, window_size=50, stride=1, batch_size=1)
    
    # Run for first 500 steps
    for _ in range(500):
        try:
            batch = next(gen)
            window = batch[0]
            result = detector.predict(window)
            errors.append(result['error'])
        except StopIteration:
            break
            
    errors = np.array(errors)
    
    # Calculate delta stats
    deltas = np.abs(np.diff(errors))
    
    print(f"Mean Error: {np.mean(errors):.6f}")
    print(f"Std Dev Error: {np.std(errors):.6f}")
    print(f"Max Error: {np.max(errors):.6f}")
    print(f"Min Error: {np.min(errors):.6f}")
    print("-" * 20)
    print(f"Mean Delta (step-to-step jump): {np.mean(deltas):.6f}")
    print(f"Max Delta: {np.max(deltas):.6f}")
    
    # Check if autoscaling would be jittery
    # If the range (Max - Min) is very small, autoscaling zooms in and makes noise look huge
    rng = np.max(errors) - np.min(errors)
    print(f"Range (Max-Min): {rng:.6f}")
    
    if rng < 0.01:
        print("Observation: Range is very small. Autoscaling will magnify noise.")
    else:
        print("Observation: Range is significant.")

if __name__ == "__main__":
    analyze_stream_variance()
