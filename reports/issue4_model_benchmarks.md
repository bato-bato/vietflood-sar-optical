# Issue #4 — Deep Learning Ablation & Cloud Occlusion Robustness Benchmark

## 1. Model Complexity & Inference Latency (`512x512` Chip)

| Model | Modality | Encoder | Params (M) | Best Valid IoU | Inference Latency (ms, GPU) |
| --- | --- | --- | ---: | ---: | ---: |
| `optical_unet_resnet18` | `optical` | `resnet18` | 14.34M | 0.8136 | 20.76 ms |
| `sar_unet_resnet18` | `sar` | `resnet18` | 14.33M | 0.6562 | 20.28 ms |
| `fusion_unet_resnet18` | `fusion` | `resnet18` | 14.35M | 0.7947 | 32.16 ms |

## 2. Independent OOD Bolivia Split (`n=15`) — Water IoU & F1 (`0% -> 90%` Cloud)

| Model | 0% Cloud IoU | 30% Cloud IoU | 60% Cloud IoU | 90% Cloud IoU | 0% F1 | 90% F1 | IoU Retention (90%/0%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `optical_unet_resnet18` | 0.7945 | 0.3211 | 0.2029 | 0.1664 | 0.8855 | 0.2853 | **20.9%** |
| `sar_unet_resnet18` | 0.7169 | 0.7169 | 0.7169 | 0.7169 | 0.8351 | 0.8351 | **100.0%** |
| `fusion_unet_resnet18` | 0.7882 | 0.7777 | 0.7743 | 0.7663 | 0.8816 | 0.8677 | **97.2%** |

## 3. Sen1Floods11 Test Split (`n=90`) — Water IoU & F1 (`0% -> 90%` Cloud)

| Model | 0% Cloud IoU | 30% Cloud IoU | 60% Cloud IoU | 90% Cloud IoU | 0% F1 | 90% F1 | IoU Retention (90%/0%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `optical_unet_resnet18` | 0.8357 | 0.3095 | 0.1790 | 0.1322 | 0.9105 | 0.2335 | **15.8%** |
| `sar_unet_resnet18` | 0.6697 | 0.6697 | 0.6697 | 0.6697 | 0.8022 | 0.8022 | **100.0%** |
| `fusion_unet_resnet18` | 0.8144 | 0.8032 | 0.7877 | 0.7642 | 0.8977 | 0.8663 | **93.8%** |

![Cloud Occlusion Robustness Curve](figures/cloud_occlusion_robustness.png)

![Bolivia OOD Visual Comparison](figures/bolivia_predictions.png)
