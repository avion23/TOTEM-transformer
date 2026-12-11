# TOTEM

PyTorch time-series tokenization and forecasting pipeline combining a 1D-Conv VQ-VAE with residual blocks and Reversible Instance Normalization (`RevIN`) to discretize univariate or 3-feature series into a 256-entry codebook, paired with a causal Transformer (`NanoGPT`) for autoregressive token forecasting.

```mermaid
flowchart LR
    A["CSV time series"] --> B["RevIN + 1D-Conv Encoder"]
    B --> C["VQ Codebook (256 tokens)"]
    C --> D["NanoGPT Forecast"]
    D --> E["Decoder + Inv-RevIN"]
```

## Setup

```bash
pip install torch numpy pandas tqdm matplotlib
```

`matplotlib` is only required when passing `--plot`. Input CSVs are read for `midprice` (or `close`), plus optional `volume` and `reward` columns.

## Usage

Both entrypoints default `--data` to a relative sample path (`../../trading/discountedRewards/data/xbt-test.csv`), so pass `--data path/to/data.csv` explicitly.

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

`train_totem.py` writes checkpoints to `models/` (`best_vqvae.pt`, `finetuned_vqvae.pt`, `best_transformer.pt`). `run_totem.py` loads `models/best_vqvae.pt` and `models/best_transformer.pt` by default unless `--vqvae` and `--transformer` are set.

## Configuration

`config.py` auto-selects `mps`, `cuda`, or `cpu` and sets `USE_FLOAT16 = False` (fp32) by default to avoid mixed-precision type mismatches. Core defaults: `CODEBOOK_SIZE = 256`, `EMBEDDING_DIM = 64`, `COMPRESSION_FACTOR = 4`, `CONTEXT_LENGTH = 96`, `OUT_LENGTH = 24`.

## Modules

- `train_totem.py`: Training CLI for `vqvae`, `finetune`, and `transformer` modes.
- `run_totem.py`: Inference, codebook usage, reconstruction analysis, and plotting CLI.
- `vqvae.py`: `RevIN`, 1D-Conv `Encoder`/`Decoder` with `ResidualStack`, and `VectorQuantizer`.
- `nanogpt.py`: Causal `NanoGPT` transformer and autoregressive `generate`.
- `data.py`: CSV feature extraction, `.npz` caching, normalization, and `TimeSeriesDataset` loaders.
- `training.py`: Training/fine-tuning loops, checkpointing, and JSON metric logging.
- `config.py`: Device selection and model/training defaults.
- `codebook_analysis.py`: Sampled dataloader codebook utilization and dead-token detection.
- `analysis.py`: Chunked encoding/reconstruction and codebook entropy metrics.
- `utils.py`: Device/dtype helpers, cache clearing, chunked inference, and codebook entry resets.

## References

- Kim, T., et al. (2021). *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift*.
- van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). *Neural Discrete Representation Learning*.
- Vaswani, A., et al. (2017). *Attention Is All You Need*.
