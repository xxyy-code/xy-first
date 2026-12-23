# CSD-MM + CW-TTA (GW-OT)

Class-Specific Disentangled Multi-Modal Feature Representation Learning for Test-Time Adaptation in Brain Tumor Segmentation.

This repo provides:
1. **Pretrain** CSD-MM on the source dataset with **entropic Gromov-Wasserstein** (`train_gw.py`)
2. **Adapt** at test time with CW-TTA (`test_time_ada_distribution_align.py`)

---

## 1. Environment

```bash
conda create -n csdmm python=3.11 -y
conda activate csdmm

# Install PyTorch matching your CUDA (example: CUDA 12.4)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

Recommended: NVIDIA GPU with ≥16GB memory. Training uses 2 GPUs by default (`torchrun`).

---

## 2. Data preparation

### 2.1 Expected layout after preprocessing

The loader reads NumPy `.npy` files. For a case id `CASE_001`, it expects:

```text
/path/to/data_root/
  vol/CASE_001_vol.npy    # image volume
  seg/CASE_001_seg.npy    # segmentation label
```

Required array format:

| File | Format | Shape | Dtype | Content |
|------|--------|-------|-------|---------|
| `*_vol.npy` | `numpy.save` | `(H, W, D, 4)` | `float32` | Four MRI modalities in order: FLAIR, T1ce, T1, T2. Each modality is z-score normalized on nonzero brain voxels. |
| `*_seg.npy` | `numpy.save` | `(H, W, D)` | `uint8` | Voxel labels `0/1/2/3` for BG / NCR / ED / ET. BraTS label `4` must be remapped to `3`. |

`vol/` and `seg/` must use these exact folder names. The split list is a plain text file with one case id per line; the id is the filename prefix before `_vol.npy` / `_seg.npy`. Example:

```text
CASE_001
CASE_002
```

### 2.2 Preprocess (optional helper)

Edit paths in `scripts/run_preprocess.sh`, then:

```bash
bash scripts/run_preprocess.sh
```

---

## 3. Train CSD-MM with GW-OT (source domain)

The structure loss is **true GW-OT** (`ot/gw_ot.py`): a transport coupling \(T\) is solved with Sinkhorn + a few conditional-gradient steps, then

\[
\sum_{i,k,j,l}|D^{\mathrm{mix}}_{ik}-D^{\mathrm{bin}}_{jl}|^2\, T_{ij}\, T_{kl}
\]

is applied per tumor class on fuse vs bi-head keypoints. This is **not** a fixed (identity) pairing of distance matrices.

Edit `scripts/run_train.sh`:

| Variable | Meaning | Default |
|----------|---------|---------|
| `DATA_ROOT` | Source data root with `vol/` and `seg/` | — |
| `TRAIN_FILE` / `TEST_FILE` | Split lists | — |
| `GPU` / `NPROC` | Visible devices / DDP processes | `0,1` / `2` |
| `LR` / `WEIGHT_DECAY` | Optimizer | `2e-4` / `1e-4` |
| `NUM_EPOCHS` / `ITER_PER_EPOCH` / `BATCH_SIZE` | Schedule (batch **per GPU**) | `1000` / `110` / `1` |
| `REGION_FUSION_START_EPOCH` | Start fuse + GW-OT terms | `100` |
| `GW_LOSS_WEIGHT` / `GW_EPS` | GW-OT weight / entropic \(\varepsilon\) | `1.0` / `0.05` |

```bash
bash scripts/run_train.sh
```

Single GPU:

```bash
NPROC=1 GPU=0 bash scripts/run_train.sh
```

Equivalent:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_gw.py \
  --dataname /path/to/source_data \
  --train_file /path/to/train_list.txt \
  --test_file /path/to/test_list.txt \
  --savepath ./output/pth \
  --csv_path ./output/csv/moegwot.csv \
  --lr 2e-4 --batch_size 1 --num_epochs 1000 \
  --region_fusion_start_epoch 100
```

Checkpoints: `output/pth/model_full_moe_gwot.pth` (and `model_full_moe_gwot_{epoch}.pth` after epoch 200, every 100).

---

## 4. CW-TTA (target domain)

Current defaults match the reported setting:

- Diagonal-Gaussian \(W_2\) on per-channel **std** (`--std_mode std`, Eq. 7 under diagonal \(\Sigma\))
- \(p_c^i\): class prevalence \(\#\{\hat y^i=c\}/(N\cdot HWD)\) (own argmax, including background)
- \(e_c^i\): mean entropy on voxels with \(\hat y^i=c\)
- Fuse alignment: **ED weight 1**, NCR/ET \(\times\) `--align_tumor_weight` (default 10)
- Gates: \(\alpha_1=0.05\), \(\alpha_2=0.1\); lr \(2\times 10^{-6}\)
- Only the first three encoder stages are updated

Edit `scripts/run_tta.sh` then:

```bash
bash scripts/run_tta.sh
```

| Variable | Meaning | Default |
|----------|---------|---------|
| `PRETRAIN` | GW-OT CSD-MM `.pth` | `./output/pth/model_full_moe_gwot.pth` |
| `LR` / `NUM_EPOCHS` / `ITER_PER_EPOCH` | Adaptation | `2e-6` / `10` / `99` |
| `ALIGN_TUMOR_WEIGHT` | NCR/ET fuse weight (ED stays 1) | `10` |
| `MASS_DELTA_RATIO` / `ENTROPY_DELTA_RATIO` | \(\alpha_1\) / \(\alpha_2\) reject / down-weight thresholds | `0.05` / `0.1` |
| `STD_MODE` | `std` or `var` | `std` |
| `EVAL_EVERY` | Eval every N epochs | `1` |

```bash
CUDA_VISIBLE_DEVICES=0 python test_time_ada_distribution_align.py \
  --dataname /path/to/target_data \
  --train_file /path/to/target_list.txt \
  --test_file /path/to/target_list.txt \
  --source_root /path/to/source_data \
  --source_train_file /path/to/train_list.txt \
  --pretrain ./output/pth/model_full_moe_gwot.pth \
  --savepath ./output/ada_pth \
  --lr 2e-6 --std_mode std \
  --mass_delta_ratio 0.05 --entropy_delta_ratio 0.1 \
  --num_epochs 10 --eval_every 1
```

Set `ITER_PER_EPOCH` to the number of cases in the target adaptation list.

**Empty-mask metrics** (in `predict.py`): Dice uses \((2|P\cap G|+\varepsilon)/(|P|+|G|+\varepsilon)\) with \(\varepsilon=10^{-8}\) (both empty \(\to\) 1; exactly one empty \(\approx 0\)). ASD: both empty \(\to 0\), exactly one empty \(\to 100\).

---

## 5. Project layout

```text
├── train_gw.py                          # CSD-MM + GW-OT pretraining
├── test_time_ada_distribution_align.py  # CW-TTA (current setting)
├── preprocess.py
├── mmformer_moe2.py
├── predict.py
├── layers.py
├── ot/gw_ot.py                          # entropic GW coupling
├── data/
├── utils/
├── scripts/
│   ├── run_preprocess.sh
│   ├── run_train.sh
│   └── run_tta.sh
└── requirements.txt
```

All paths are passed via CLI / shell variables; nothing is hard-coded to a local machine path.
