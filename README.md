# TOTEM

PyTorch time-series tokenization and forecasting pipeline combining a 1D-Conv VQ-VAE with residual blocks and Reversible Instance Normalization (`RevIN`) to discretize univariate or 3-feature series into a 256-entry codebook, paired with a causal Transformer (`NanoGPT`) for autoregressive token forecasting.

## Setup

```bash
pip install torch numpy pandas tqdm matplotlib
```

`matplotlib` is only required when passing `--plot`.

## Usage

Training runs in two stages: first fit (and optionally EMA-fine-tune) the VQ-VAE tokenizer, then train `NanoGPT` on the resulting discrete token sequences. Pass `--data PATH` explicitly to a CSV containing `midprice` or `close`, with optional `volume` and `reward` columns (`--feature_mode single` uses only the primary price column; `multi` uses up to 3 columns).

```bash
# 1. Train VQ-VAE (--feature_mode single|multi)
python3 train_totem.py --mode vqvae --data path/to/data.csv --feature_mode multi --epochs 10

# 2. Fine-tune VQ-VAE with EMA codebook updates and dead-entry resets
python3 train_totem.py --mode finetune --data path/to/data.csv --feature_mode multi --vqvae_path models/best_vqvae.pt --epochs 3

# 3. Train NanoGPT on quantized tokens
python3 train_totem.py --mode transformer --data path/to/data.csv --feature_mode multi --vqvae_path models/finetuned_vqvae.pt --epochs 15

# 4. Forecast and analyze codebook utilization / reconstruction
python3 run_totem.py --data path/to/data.csv --mode multi --vqvae models/finetuned_vqvae.pt --transformer models/best_transformer.pt --steps 30 --analyze --analyze_recon --plot
```

`train_totem.py` writes checkpoints to `models/` (`best_vqvae.pt`, `finetuned_vqvae.pt`, `best_transformer.pt`; override with `--save_dir`) and accepts `--batch_size`, `--lr`, and `--weight_decay`. `run_totem.py` loads `models/best_vqvae.pt` and `models/best_transformer.pt` by default unless `--vqvae` and `--transformer` are set, and supports `--temps`, `--top_k`, `--samples`, and `--plot_dir`.

## Configuration

`config.py` auto-selects `mps`, `cuda`, or `cpu` and exposes editable model and training hyperparameters:

- VQ-VAE: `CODEBOOK_SIZE = 256`, `EMBEDDING_DIM = 64`, `COMPRESSION_FACTOR = 4`, `COMMITMENT_COST = 1.5`
- NanoGPT: `CONTEXT_LENGTH = 96`, `OUT_LENGTH = 24`, `MODEL_DIM = 128`, `NUM_HEADS = 4`, `NUM_LAYERS = 6`
- Training: `EPOCHS = 5`, `LR = 1e-4`, `WEIGHT_DECAY = 1e-4`, `BATCH_SIZE = 32` (`16` on CPU)

## References

- Kim, T., et al. (2021). *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift*.
- van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). *Neural Discrete Representation Learning*.
- Vaswani, A., et al. (2017). *Attention Is All You Need*.
