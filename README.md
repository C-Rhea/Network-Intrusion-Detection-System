# Real-Time Anomaly Detection System (VAE)

This project implements a VAE-based anomaly detection system for network traffic using the NSL-KDD dataset.

## Features
- **Real-Time Simulation**: Simulates network traffic using a sliding window approach.
- **VAE Models**: Includes a Baseline Dense VAE and a Lightweight VAE.
- **Dashboard**: Interactive Streamlit dashboard for real-time monitoring.
- **PyTorch**: Implemented using PyTorch.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install torch torchvision
   ```

2. **Data**:
   The system will automatically attempt to download the NSL-KDD dataset to the `data/` directory on the first run.

## Usage

### 1. Train the Model
Train the baseline or lightweight model. This will also preprocess the data and save the scaler/threshold.
```bash
python src/train.py --model baseline --epochs 10
# Or
python src/train.py --model lightweight --epochs 10
```

### 2. Run the Dashboard
Launch the real-time dashboard.
```bash
./run_dashboard.sh
# Or
streamlit run src/dashboard.py
```

## Project Structure
- `src/data_loader.py`: Data loading and preprocessing.
- `src/vae_model.py`: PyTorch VAE model definitions.
- `src/train.py`: Training script.
- `src/inference.py`: Inference logic.
- `src/dashboard.py`: Streamlit dashboard.
- `src/metrics.py`: Evaluation utilities.
