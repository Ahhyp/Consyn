# ConfSyn

Confidence-Gated Drug Synergy Prediction with Multimodal Fusion.

## Environment

```bash
conda create -n confsyn python=3.10
```

If you use a HuggingFace mirror:
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## Quick Test

```bash
python main.py --folds 1 --epochs 10 --device cpu
```

## Training

### Pre-compute ChemBERTa embeddings (once)

```bash
python Utils/precompute_chemberta.py
```

### Full training (best config)

```bash
python main.py \
    --beta 0.0 --gamma-uni 0.5 --alpha 7.0 --gamma-reg 0.5 \
    --use-r-drop --fusion-type gate \
    --learning-rate 0.0001 \
    --hgt-layers 2 --hgt-heads 4 --hgt-dropout 0.1 --hgt-out-channels 768 \
    --epochs 200 --folds 5
```

### Ablation

```bash
# Graph Only
python main.py --beta 0.0 --gamma-uni 0.0

# Bio Only
python main.py --ablation-mode bio_only

# No R-Drop
python main.py --alpha 0.0

# Concat fusion (no gate)
python main.py --fusion-type concat
```

### Cross-validation modes

```bash
# Sample-level split (default)
python main.py --cv-mode 1

# Cell-line-level split
python main.py --cv-mode 2

# Drug-pair-level split
python main.py --cv-mode 3
```
