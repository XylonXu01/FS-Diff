# [INFFUS 25]FS-Diff: Semantic Guidance and Clarity-Aware Simultaneous Multimodal Image Fusion and Super-Resolution

[![arxiv](https://img.shields.io/badge/Arxiv-2509.09427-red)](https://arxiv.org/abs/2509.09427) [![Elsevier](https://img.shields.io/badge/Elsevier-INFFUS-FF6C00)](https://www.sciencedirect.com/science/article/abs/pii/S1566253525002192?via%3Dihub)

<div align="center">
  <h2>AVMS Dataset</h2>
</div>

<div align="center">
  <img src="assets/1.png" alt="AVMS" width="80%">
</div>

## 📊 Preview

<div align="center">
  <img src="assets/2.png" alt="preview" width="90%">
</div>

## 📋 Details

### 📷 Sensor
DJI M30T, Its infrared camera operates within a spectral range of 8-14µm. The optical centers of the infrared and visible cameras are 3 cm apart.

### 📍 Main Scene
- The aerial photography location is in Foshan, Guangdong, China.

### 📁 Dataset Information
- **Size**: 600 image pairs
- **Format**: 
  - IR: 24-bit grayscale
  - Visible: 24-bit RGB
- **Resolution**: 512×512 pixels
- **Alignment**: All pairs are precisely registered
- **Annotations**: 8,891 labeled instances across 7 categories
  > Note: We welcome feedback on annotation quality

### Statistics

| Category | Objects | Images | Coverage |
|:---------|--------:|-------:|----------:|
| Car | 8,046 | 419 | 86.75% |
| Person | 526 | 118 | 24.43% |
| Bus | 113 | 79 | 16.36% |
| Truck | 157 | 86 | 17.81% |
| E-Bike | 4 | 2 | 0.41% |
| Tent | 138 | 54 | 11.18% |
| Boat | 7 | 7 | 1.45% |
| **Total** | **8,991** | **483** | - |

## 📥 Download

<div align="center">

[![Google Drive](https://img.shields.io/badge/Google%20Drive-4285F4?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/10N7X3N-aM3qbwXHOkUXckia9EvL1Kjq3?usp=sharing)
[![Baidu Yun](https://img.shields.io/badge/Baidu%20Yun-2932E1?style=for-the-badge&logo=baidu&logoColor=white)](https://pan.baidu.com/s/1k2x70FSdWtKpwwh8Kh0GVA?pwd=idrs)

</div>

## 🚀 Usage

### Environment Setup
Use Python 3.11 and set `CUDA_HOME` to your CUDA toolkit directory.

```bash
pip install -r requirement.txt
mkdir -p vendor/Vim
curl -fL https://github.com/hustvl/Vim/archive/dd0358ad1e42701f22afbefa0717cc8825cf9f45.tar.gz \
    | tar -xz --strip-components=1 -C vendor/Vim
bash build_extensions.sh
```

Training and inference use `cuda:0` by default. To select another GPU, set `CUDA_VISIBLE_DEVICES`.

### Pretrained Models

<div align="center">

[![Google Drive](https://img.shields.io/badge/Google%20Drive-4285F4?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1Phz2CMzWu38dyvyPQU0ZOEFF7i8bMnFN)
[![Baidu Yun](https://img.shields.io/badge/Baidu%20Yun-2932E1?style=for-the-badge&logo=baidu&logoColor=white)](https://pan.baidu.com/s/1Tef67YP5Vp78hyOraboI9g?pwd=fsdf)

</div>

Download the contents of `fsdiff-weight` to `model/weight/` (Baidu extraction code `fsdf`). All three scales share the same DA-CLIP encoder.

| Model | Weight Path |
|---|---|
| DA-CLIP | `model/weight/daclip.pt` |
| FS-Diff ×2 | `model/weight/x2/best.pt` |
| FS-Diff ×4 | `model/weight/x4/best.pt` |
| FS-Diff ×8 | `model/weight/x8/best.pt` |

### infer
```bash
python infer.py --scale 4 --mode both-lr --native-inputs \
    --ir examples/ir.png --vi examples/vi.png \
    --output outputs/result.png
```

Omit `--native-inputs` for low-resolution inputs.

### train
Training requires only the DA-CLIP weights. Place aligned infrared, visible and fused target images with matching filenames in `dataset/ir/`, `dataset/vi/` and `dataset/target/`, respectively.

```bash
python sr.py --scale 4 --data dataset \
    --steps 10000 --run outputs/train-x4
```

## 🎓 Citation

Please cite our paper:

```bibtex
@article{FS-Diff,
  title={FS-Diff: Semantic guidance and clarity-aware simultaneous multimodal image fusion and super-resolution},
  author={Jie, Yuchan and Xu, Yushen and Li, Xiaosong and Zhou, Fuqiang and Lv, Jianming and Li, Huafeng},
  journal={Information Fusion},
  pages={103146},
  year={2025},
  publisher={Elsevier}
}
```
