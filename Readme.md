# **[ACM TOMM] Reliability-Aware Multi-View Fusion for Robust Multimodal Sarcasm Detection with Incomplete Observations**

> RAMVF: A robust multimodal sarcasm detection model that dynamically fuses text and image views with reliability-aware weighting, handling incomplete observations gracefully.

## Environment Requirements

- Python >= 3.9 (tested on 3.9.19)
- CUDA >= 11.8
- PyTorch >= 2.4.1

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/RAMVF.git
cd RAMVF

# Create conda environment (recommended)
conda create -n ramvf python=3.9.19 -y
conda activate ramvf

# Install dependencies
pip install -r requirements.txt
```

The model will automatically download `openai/clip-vit-base-patch32` from HuggingFace on first run.

## Data preparation

### Preprocessed dataset (recommended)

The complete RAMVF dataset, including the saved masked images and processed text files, is available from [Baidu Netdisk](https://pan.baidu.com/s/1n18nWg3ticO4A3bcNwqibA?pwd=wh5c) (access code: `wh5c`). Using this archive avoids running the preprocessing script locally.

The dataset was compressed by WinRAR as a split ZIP archive containing `MMSD.zip`, `MMSD.z01`, and `MMSD.z02`. Download **all three files** into the same directory and keep their original filenames. Open or right-click `MMSD.zip` with WinRAR and extract it; WinRAR will read `MMSD.z01` and `MMSD.z02` automatically. Do not extract or rename the `.z01` and `.z02` volumes separately.

After extraction, use the extracted dataset root as `--data_path`. Its structure is:

```text
data/
├── dataset_image/                  # original images
├── text_json_clean/                # original MMSD text
├── text_json_final/                # corrected MMSD 2.0 text
├── mask/
│   ├── radio_0/
│   │   ├── dataset_image/
│   │   ├── text_json_clean/
│   │   └── text_json_final/
│   ├── radio_20/
│   └── ...
└── mask_block/
    ├── radio_0/
    │   ├── dataset_image/
    │   ├── text_json_clean/
    │   └── text_json_final/
    ├── radio_20/
    └── ...
```

To train with the patch/random-word data:

```bash
cd src
python main.py --data_path ../data --mask_method patch \
  --image_mask_ratio 20 --text_mask_ratio 20 --text_name text_json_final
```

Use `--mask_method block` for `mask_block`. Either mask ratio may be omitted to load that modality from the original source directory, and image/text ratios may be different.

## Citation

If you find this work useful, please cite:

```bibtex
@article{guo2026reliability,
  title={Reliability-Aware Multi-View Fusion for Robust Multimodal Sarcasm Detection with Incomplete Observations},
  author={Guo, Hao and Huang, Subin and Chen, Junjie and Geng, Zhifa and Liu, Sanmin and Kong, Chao},
  journal={ACM Transactions on Multimedia Computing, Communications and Applications},
  year={2026},
  publisher={ACM New York, NY}
}
```

## License

This project is released for academic research purposes.
