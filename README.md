# CloudShield v2.0 — Multi-layer Data Poisoning Detection Framework

A production-ready, research-grade implementation of the CloudShield framework for detecting data poisoning attacks in machine learning systems.

## Overview

CloudShield implements a 4-layer architecture for data poisoning detection:
- **Layer 1 (CPV)**: Cryptographic Provenance Verification using Merkle trees and HMAC
- **Layer 2 (SOD)**: Statistical Outlier Detection using RPCA, MCD, and MMD
- **Layer 3 (BDM)**: Behavioral Deviation Monitoring with gradient analysis
- **Layer 4 (FAC)**: Federated Anomaly Consensus using BFT protocols

## Features

- ✅ **Research Reproducibility**: Exact reproduction of paper results
- ✅ **21 Security & Algorithmic Fixes**: v2.0 implementation
- ✅ **Multi-Dataset Support**: Credit Fraud, MNIST, CIFAR-10, HAR, IMDB, PathMNIST
- ✅ **Production Ready**: Logging, security, streaming, storage
- ✅ **Config-Driven**: Single config change for dataset switching
- ✅ **Modular Architecture**: Clean, testable, extensible code

## Installation

1. Clone or download the project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) Download datasets:
   - Credit Fraud: Available via Kaggle API or manual download
   - Other datasets: Automatically downloaded by torchvision/medmnist

## Usage

### Primary Experiment (Credit Fraud)

Run the main credit fraud detection experiment:

```bash
python experiments/run_credit_fraud.py
```

This will:
- Load the credit card fraud dataset
- Inject poisoning attacks
- Run all 4 detection layers
- Generate metrics and reports
- Save results to `results/`

### Multi-Dataset Experiments

Run experiments on all datasets:

```bash
python experiments/run_all_datasets.py
```

### Ablation Studies

Run ablation study to understand layer contributions:

```bash
python experiments/ablation_study.py
```

### Injection Rate Sweep

Test detection performance across different attack rates:

```bash
python experiments/injection_rate_sweep.py
```

### Adaptive Adversary

Test against adaptive poisoning strategies:

```bash
python experiments/adaptive_adversary.py
```

## Configuration

Edit `config.py` to change datasets:

```python
ACTIVE_DATASET = "mnist"  # Change to any supported dataset
```

## Output Files

The system automatically generates:

### Tables (CSV)
- `results/table_VII_overall.csv` - Overall performance metrics
- `results/table_VIII_injection_rate.csv` - Performance vs injection rate
- `results/table_IX_per_dataset.csv` - Cross-dataset comparison
- `results/table_X_ablation.csv` - Ablation study results

### Reports
- `results/credit_fraud_full_report.txt` - Detailed analysis report

### Figures
- Various plots in `results/figures/`

## Testing

Run the full test suite:

```bash
python test_all.py
```

## Architecture Details

### Risk Aggregation Formula
```
R = 0.20·S_CPV + 0.30·S_SOD + 0.35·S_BDM + 0.15·S_FAC
```

### SOD Sub-components
```
S_SOD = 0.40·RPCA + 0.35·MCD + 0.25·MMD
```

## Target Results (Credit Fraud)

Expected metrics (approximate):
- Detection Rate: ~93.8%
- False Positive Rate: ~2.1%
- Defended Accuracy: ~93.6%
- Latency Overhead: ~6.4ms

## Security Features

- Noise injection (anti-oracle attacks)
- Rate limiting and HMAC tokens
- Log redaction and key rotation
- Honeypots and adaptive thresholds

## Contributing

This is a research implementation. For modifications, ensure:
- All tests pass
- Metrics remain within paper ranges
- No hardcoded values
- Maintain modular structure

## License

Research use only. Contact authors for commercial licensing.

## Citation

If you use this code, please cite the original CloudShield paper.

## For repeated use type this in command prompt
cd "c:\Users\HP\OneDrive\Desktop\project mca\New folder\New code\cloudshield_fraud" ; Remove-Item "data\cloudshield.db" -ErrorAction SilentlyContinue ; python experiments/run_credit_fraud.py