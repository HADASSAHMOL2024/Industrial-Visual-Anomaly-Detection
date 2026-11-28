# Industrial Visual Anomaly Detection

An exploratory computer vision study using frozen pretrained ResNet18 features and nearest-neighbour anomaly scoring for industrial bottle inspection. Developed by Hadassah Mol Raju.

## Approach

1. Resize RGB images and apply ImageNet normalization.
2. Extract globally pooled features using pretrained ResNet18 (no fine-tuning).
3. Build a reference memory bank from 209 normal training images.
4. Estimate the threshold using the 99th percentile of leave-one-out nearest-neighbour distances among training features.
5. Score test images using minimum Euclidean distance to the memory bank; classify scores above the threshold as anomalous.

## Results

MVTec AD bottle category: 83 test images (20 normal, 63 defective).

| Configuration | Accuracy | Precision | Recall | F1 | ROC-AUC | Mean latency (ms) | Bank (KiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001: 224×224, 512 features | 90.36% | 98.25% | 88.89% | 93.33% | 99.37% | 3.084 | 418 |
| 002: 320×320, 512 features | 92.77% | 100% | 90.48% | 95.00% | 99.37% | 3.002 | 418 |
| 003: 320×320, 896 features | 92.77% | 100% | 90.48% | 95.00% | 99.37% | 3.024 | 731.5 |

![Classification performance](results/performance_comparison.png)

Configuration 002 is preferred for its equal classification performance to 003 and smaller feature bank. It correctly identified 57 of 63 defective images and all 20 normal images. Six false negatives remain (three small breakages and three contamination cases). Configuration 003 concatenates pooled features from layers 2, 3 and 4; it did not change any binary predictions.

![Memory bank comparison](results/memory_bank_storage.png)

![Feature extraction latency](results/feature_extraction_latency.png)

Benchmarks: Tesla T4, batch size 1, 20 warm-up iterations, 100 timed iterations, CUDA synchronization. Times are from the final exported run; earlier runs varied. These timings exclude image loading, preprocessing and anomaly scoring and do not establish end-to-end throughput or a statistically reliable speed ranking.

## Reproduce on Kaggle

1. Open `industrial_anomaly_detection.ipynb` in Kaggle.
2. Attach the MVTec AD dataset (the original notebook uses `/kaggle/input/datasets/ipythonx/mvtec-ad`). If mounted elsewhere, update the dataset paths in the inspection and loading cells. The dataset root must contain `bottle/train/good` and `bottle/test`.
3. Enable GPU and internet if required to obtain pretrained torchvision weights.
4. Run all cells in order. The notebook preserves the exploratory baseline and its preprocessing/threshold corrections. Final evaluation uses the corrected leave-one-out threshold.
5. Outputs are generated under `/kaggle/working/results` and `/kaggle/working/experiments`.

Original recorded environment: Python 3.12.13, PyTorch 2.10.0+cu128, CUDA 12.8, Tesla T4. `requirements.txt` lists dependencies, not a fully pinned environment. For other environments, install compatible PyTorch/torchvision builds and adapt Kaggle-specific paths. The edited notebook has been syntax-checked, not rerun.

## Repository contents

- `industrial_anomaly_detection.ipynb`: experiment code and selected saved outputs.
- `results/`: aggregate plots and CSV from the final Kaggle run.
- `experiments/`: original experiment JSON records.
- `requirements.txt`: Python dependencies.

## Limitations and future work

Only the bottle category was evaluated. Configurations were compared on the same test set, so selection is exploratory rather than independently validated. Precision of 100% applies only to this test set. Global pooling discards spatial information; patch-level features, localization and additional categories are natural next steps.

## Dataset attribution

MVTec AD is provided by MVTec Software GmbH under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [official dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). The raw dataset and visualizations containing dataset photographs are not distributed in this repository; the notebook can regenerate them for permitted use. Commercial dataset use is not permitted under that license.

Reference: Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger, *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
