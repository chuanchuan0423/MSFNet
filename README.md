# MSFNet

**Official PyTorch implementation of "MSFNet: Multi-scale Frequency-aware Network for Joint Rain Removal and Dehazing"** (Signal Processing).

MSFNet is a three-stage coarse-to-fine encoder–decoder for joint rain and haze removal. It couples:

- **MSFC / MSAM** — multi-scale feature collection with sample-adaptive scale attention;
- **ADDF** — adaptive dual-path dynamic filtering in stage-terminal blocks (texture preservation vs. global recovery);
- **MEFS** — multi-branch enhanced frequency separation in all residual blocks.

## Environment

```bash
conda env create -f environment.yml      # env name: SFNET (PyTorch 1.8.1 + CUDA 11.1)
conda activate SFNET
pip install ./pytorch-gradual-warmup-lr  # GradualWarmupScheduler used by train.py
```

## Datasets

| Dataset | Source |
|---|---|
| RainCityscapes | [xw-hu/DAF-Net](https://github.com/xw-hu/DAF-Net) (obtain images via Cityscapes) |
| Rain13K | [swz30/MPRNet](https://github.com/swz30/MPRNet) |
| StateHaze1K | [figshare 10.6084/m9.figshare.29581505](https://doi.org/10.6084/m9.figshare.29581505) |
| RESIDE-6K | [HUSTSYJ/DA_dahazing](https://github.com/HUSTSYJ/DA_dahazing) |
| RainCityscapes++ | [ICASSP 2022 paper](https://doi.org/10.1109/ICASSP43922.2022.9746588) (from original providers) |
| Rain-Haze Synscapes | [EAAI 2025 paper](https://doi.org/10.1016/j.engappai.2025.110490) (from original providers) |

Each joint/dehazing task directory contains paired `TRAIN.txt` / `TEST.txt` lists (two columns: input path + ground-truth path). Rain13K follows the official `train/<subset>/input|target` layout.

## Training

Joint rain–haze benchmarks (Table 1 of the paper; RC/RC++ 300 epochs, Synscapes 500 epochs, batch 8):

```bash
python main.py --mode train --dataroot <path/to/AAA-Dataset> --task_name raincityscape --batch_size 8 --num_epoch 300 --save_freq 4 --valid_freq 4
python main.py --mode train --dataroot <path/to/AAA-Dataset> --task_name raincityscape_pp --batch_size 8 --num_epoch 300 --save_freq 4 --valid_freq 4
python main.py --mode train --dataroot <path/to/AAA-Dataset> --task_name rainhaze_synscapes --batch_size 8 --num_epoch 500 --save_freq 4 --valid_freq 4
```

Single-task benchmarks:

```bash
# StateHaze1K (Table 3; lr 3e-4, 1000 epochs)
python main.py --mode train --dataroot <path/to/AAA-Dataset> --task_name StateHaze-1K --learning_rate 3e-4 --num_epoch 1000

# RESIDE-6K (Table 4; lr 1e-4 default, 1000 epochs)
python main.py --mode train --dataroot <path/to/AAA-Dataset> --task_name RESIDE-6K --num_epoch 1000

# Rain13K (Table 2; lr 3e-4, batch 8, 1000 epochs; per-subset Best models are saved automatically)
python main_multi_test.py --dataroot <path/to/AAA-Rain> --train_dataset Rain13K --test_datasets Test100,Rain100H,Rain100L,Test2800,Test1200 --batch_size 8 --learning_rate 3e-4 --num_epoch 1000
```

## Testing

Joint and dehazing benchmarks (Table 1/3/4):

```bash
python main.py --mode test --dataroot <path/to/AAA-Dataset> --task_name <task_name> --test_model <path/to/checkpoint.pkl>
```

Rain13K (Table 2; per subset):

```bash
python test_custom.py --test_model <path/to/Best_<subset>.pkl> --dataroot <path/to/AAA-Rain> --test_datasets <subset> --crop_border 8
```

Standalone metric computation (Y-channel PSNR/SSIM, border 8):

```bash
python calculate_metrics_basicsr.py --dataset <task_name> --crop_border 8
```

StateHaze1K per-severity evaluation (thin / moderate / thick):

```bash
python scripts/state_test_grouped.py   # MSFNet-specific; see script header for arguments
```

## Pre-trained Models

Pre-trained weights for reproducing the results in the paper will be made publicly available upon acceptance.

## Citation

If you find this code useful, please cite:

```bibtex
@article{msfnet2026,
  title={MSFNet: Multi-scale Frequency-aware Network for Joint Rain Removal and Dehazing},
  author={TODO},
  journal={Signal Processing},
  year={2026}
}
```
