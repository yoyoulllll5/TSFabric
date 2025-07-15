# TS-Fabric  
*A Time-Series Fabric-Defect Dataset with Uncontrolled Illumination and Speed Variations*

---

## 1  Overview
`TS-Fabric` is a time-series fabric-defect dataset collected on an industrial inspection line.  
It captures **three fabric textures**, each filmed under multiple **illumination levels (I)** and **weaving speeds (FPR)**, and includes pixel-level defect masks.  
The dataset is designed to benchmark spatio-temporal detection models in genuinely challenging, production-like conditions.

Key features  | Value
:--------------|:------
Textures        | 3 (Texture-1, 2, 3)
Sequences       | (121~555 k frames)
Image size      | 800 × 640 px (gray)
Defect types    | Cuts, oil-stains, scratches, **cut-lines**, etc.
Annotations     | Binary masks per frame
---
### Overview of the proposed  \textbf{time-series} fabric dataset (TSfabrics).

|                | Texture |  Speed  | Frames Per Rotation | Illumination | Gray Level Distribution | Normal w/o cutlines | Normal w cutlines | Anomaly | Total |
|:--------------:|:-------:|:-------:|:-------------------:|:------------:|:-----------------------:|:-------------------:|:-----------------:|:-------:|:-----:|
| T1_S164_I199_1 |    1    |   high  |         164         |    bright    |           199           |         1198        |         14        |    0    |  1212 |
| T1_S164_I192_1 |    1    |   high  |         164         |    bright    |           192           |         957         |         43        |    20   |  1020 |
| T1_S164_I193_1 |    1    |   high  |         164         |    bright    |           193           |         987         |         40        |    10   |  1037 |
|  T1_S164_I36_1 |    1    |   high  |         164         |     dark     |            36           |         1733        |         74        |    0    |  1807 |
|  T1_S179_I35_1 |    1    |   high  |         179         |     dark     |            35           |         1732        |         75        |    0    |  1807 |
|  T1_S102_I74_1 |    1    |   high  |         102         |    normal    |            74           |         991         |         68        |   121   |  1180 |
| T1_S174_I108_1 |    1    |   high  |         174         |    normal    |           108           |         390         |         74        |   153   |  617  |
| T1_S177_I108_1 |    1    |   high  |         177         |    normal    |           108           |        15749        |        682        |    0    | 16431 |
| T1_S174_I111_1 |    1    |   high  |         174         |    normal    |           111           |        17838        |        786        |    6    | 18630 |
| T1_S148_I108_1 |    1    |   high  |         148         |    normal    |           108           |         2370        |        145        |   747   |  3262 |
| T1_S148_I108_2 |    1    |   high  |         148         |    normal    |           108           |         4428        |        209        |   167   |  4804 |
| T1_S555_I117_1 |    1    |   low   |         555         |    normal    |           117           |        17679        |        765        |    21   | 18465 |
| T1_S478_I118_1 |    1    |   low   |         478         |    normal    |           118           |         2895        |        104        |   248   |  3247 |
| T1_S478_I118_2 |    1    |   low   |         478         |    normal    |           118           |         2961        |        126        |   117   |  3204 |
|  T2_S466_I39_1 |    2    |   low   |         466         |     dark     |            39           |         4099        |        191        |    0    |  4290 |
| T2_S287_I185_1 |    2    | regular |         287         |    bright    |           185           |         1052        |         51        |    75   |  1178 |
| T2_S287_I184_1 |    2    | regular |         287         |    bright    |           184           |         1729        |         78        |    0    |  1807 |
|  T2_S262_I52_1 |    2    | regular |         262         |     dark     |            52           |         1549        |         73        |    0    |  1622 |
|  T2_S262_I45_1 |    2    | regular |         262         |     dark     |            45           |         1461        |         65        |    0    |  1526 |
|  T2_S303_I44_1 |    2    | regular |         303         |     dark     |            44           |         1796        |         12        |    0    |  1808 |
| T3_S165_I175_1 |    3    |   high  |         165         |    bright    |           175           |         1789        |         18        |    0    |  1807 |
| T3_S165_I178_1 |    3    |   high  |         165         |    bright    |           178           |         1727        |         81        |    0    |  1808 |
| T3_S165_I178_2 |    3    |   high  |         165         |    bright    |           178           |         1733        |         74        |    0    |  1807 |
|     Total_1    |    -    |    -    |          -          |       -      |            -            |        88843        |        3848       |   1685  | 94376 |

## 2  Folder Layout

```text
TS-Fabric/
├─ IMAGE/
│   ├─ T1_S245_I119_1/            # ID: Texture 1, speed 245, illum 119
│   │   └─ *.jpg
│   └─ ...
├─ ANNOTATION/  
│   ├─ T1_S245_I119_1/            
│   │   ├─ cutline
│   │   │   └─ *.png
│   │   ├─ defect
│   │   │   └─ *.png
│   └─ ...
```

File naming rule: **`T[tex]_S[speed]_I[illum]_idx`**

---

## 3  Key Scripts & Configs

Before running any scripts, please install all dependencies using:

```bash
pip install -r requirements.txt

```

| Script                | Purpose                                                  | YAML Config                               | Run Example |
|-----------------------|----------------------------------------------------------|-------------------------------------------|-------------|
| `apply_defect.py` | Inject continuous / cut-line defects for data augmentation | `configs/config_apply_defect.yaml`        | `python apply_defect.py --cfg configs/config_apply_defect.yaml` |
| `main.py`    | Train / test **TS-ResNet** (3D ResNet-18 + LSTM) baseline | `configs/config.yaml`                     | `python main_lstm.py --config configs/config.yaml` |

---

## 4  Baseline Model: TS-ResNet

* **Backbone** : 3D ResNet-18  
* **Temporal head** : single-layer LSTM (hidden dim = 256)  
* **Classifier** : FC → 3 classes (normal, cut-line, defect)  
* **Loss** : Frame-wise Cross-Entropy  

The architecture of the TS-ResNet baseline model is illustrated in the figure below:
![](picture/framework.png)

---

## 5  Technical Validation

**Performance under varying illumination and speed conditions.**
Each row group corresponds to a fixed training configuration. Test data vary in either speed, illumination, or both. Results show that high similarity in environmental conditions leads to better performance, while illumination mismatch—especially reduced brightness—has a more pronounced negative effect.

| Train Data (Speed & Illumination)       | Test Data         | Similar Speed? | Similar Illumination? | Precision | Recall  | F1     |
|----------------------------------------|-------------------|----------------|------------------------|-----------|---------|--------|
| T1_S164_I192_1 (high speed, bright)    | T1_S164_I199_1    | ✓ (high)       | ✓ (bright)             | 83.28%    | 66.58%  | 74.00% |
|                                        | T1_S164_I193_1    | ✓ (high)       | ✓ (bright)             | 92.87%    | 86.53%  | 89.59% |
|                                        | T1_S164_I36_1     | ✓ (high)       | ✗ (dark)               | 67.95%    | 50.00%  | 57.61% |
|                                        | T1_S179_I35_1     | ✓ (high)       | ✗ (dark)               | 67.92%    | 50.00%  | 57.60% |
|                                        | T1_S102_I74_1     | ✗ (low)        | ✗ (dark)               | 27.99%    | 33.33%  | 30.43% |
|                                        | T1_S174_I108_1    | ✓ (high)       | ✗ (regular)            | 21.08%    | 33.33%  | 25.83% |
|                                        | T1_S177_I108_1    | ✓ (high)       | ✗ (regular)            | 47.93%    | 50.00%  | 48.94% |
|                                        | T1_S174_I111_1    | ✓ (high)       | ✗ (regular)            | 31.92%    | 33.33%  | 32.61% |
|                                        | T1_S148_I108_1    | ✓ (high)       | ✗ (regular)            | 57.56%    | 33.42%  | 42.29% |
|                                        | T1_S148_I108_2    | ✓ (high)       | ✗ (regular)            | 30.75%    | 33.33%  | 31.99% |
| T2_S287_I185_1 (middle speed, bright)  | T2_S466_I39_1     | ✗ (low)        | ✗ (dark)               | 49.94%    | 49.78%  | 49.86% |
|                                        | T2_S287_I184_1    | ✓ (middle)     | ✓ (bright)             | 81.74%    | 82.26%  | 82.00% |
|                                        | T2_S262_I52_1     | ✓ (middle)     | ✗ (dark)               | 59.73%    | 59.00%  | 59.36% |
|                                        | T2_S262_I45_1     | ✓ (middle)     | ✗ (dark)               | 60.41%    | 61.61%  | 61.00% |
|                                        | T2_S303_I44_1     | ✗ (low)        | ✗ (dark)               | 59.72%    | 53.29%  | 56.32% |
| T3_S165_I175_1 (high speed, bright)    | T3_S165_I178_1    | ✓ (high)       | ✓ (bright)             | 97.81%    | 91.23%  | 94.41% |
|                                        | T3_S165_I178_2    | ✓ (high)       | ✓ (bright)             | 97.98%    | 90.68%  | 94.18% |



**Evaluation using T1_S245_I119_1 as training data (middle speed, regular illumination).**
Despite consistent illumination, the model performs poorly under low-speed testing scenarios. In contrast, high-speed test sequences improve F1-scores significantly, indicating that motion continuity contributes strongly to model performance.

| Train Data              | Test Data         | Similar Speed? | Similar Illumination? | Precision | Recall  | F1     |
|-------------------------|-------------------|----------------|------------------------|-----------|---------|--------|
| T1_S245_I119_1          | T1_S174_I108_1    | ✗ (low)        | ✓ (regular)            | 37.66%    | 42.75%  | 40.05% |
| (middle speed, regular) | T1_S177_I108_1    | ✗ (low)        | ✓ (regular)            | 33.29%    | 31.64%  | 32.44% |
|                         | T1_S174_I111_1    | ✗ (low)        | ✓ (regular)            | 33.35%    | 42.42%  | 37.34% |
|                         | T1_S148_I108_1    | ✗ (low)        | ✓ (regular)            | 40.05%    | 40.86%  | 40.45% |
|                         | T1_S148_I108_2    | ✗ (low)        | ✓ (regular)            | 39.96%    | 58.90%  | 47.62% |
|                         | T1_S555_I117_1    | ✗ (high)       | ✓ (regular)            | 86.35%    | 91.85%  | 89.01% |
|                         | T1_S478_I118_1    | ✗ (high)       | ✓ (regular)            | 92.81%    | 87.82%  | 90.25% |

---

## 6  Usage Example

```bash
# 1. Inject continuous defects (optional)
python scripts/apply_defect.py --config tools/config.yaml

# 2. Train + test baseline on all protocols
python scripts/main.py --config tools/config.yaml
```

Outputs (per protocol):

```
.../TTResult/protocol_x/
├─ model_epoch_*.pth
└─ result.xlsx      # Accuracy / Precision / Recall / F1
```

---


## 7  Contact

Questions or pull requests are welcome!  
✉️ kaya1022@g.ncu.edu.tw
