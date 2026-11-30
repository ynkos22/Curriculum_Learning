# Phase 2 Multi-Horizon Transfer Evaluation Summary

## 1. Transfer Performance Across Horizons (All 14 Held-Out Tasks)

| Condition | $S_{\text{final}}$ @0 | $S_{\text{final}}$ @5M | $S_{\text{final}}$ @10M | $S_{\text{final}}$ @20M | $S_{\text{final}}$ @40M | $D_{\text{AUC}}$ @40M | $\Delta D_{\text{AUC}}$ @40M (95% CI) | $p$ vs Scratch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **From Scratch** | 0.0% | 3.6% | 11.6% | 25.2% | 35.6% | 0.773 | 0.000 (ref) | -- |
| **Easy-Only** | 1.0% | 5.4% | 12.6% | 26.0% | 34.4% | 0.765 | +0.008 [-0.050, +0.058] | 0.779 |
| **Medium-Only** | 15.4% | 24.0% | 33.3% | 45.5% | 51.7% | 0.578 | +0.196 [+0.062, +0.337] | 0.023* |
| **Hard-Only** | 26.3% | 33.4% | 43.4% | 51.0% | 59.1% | 0.502 | +0.271 [+0.113, +0.441] | 0.009** |
| **Uniform Mix** | 2.8% | 11.1% | 21.4% | 28.0% | 41.0% | 0.723 | +0.051 [-0.022, +0.122] | 0.203 |
| **Curriculum** | 2.9% | 7.0% | 16.6% | 24.8% | 31.9% | 0.776 | -0.002 [-0.045, +0.045] | 0.933 |

## 2. Subset Breakdown at 40M Steps (Learnable, Ultra-Hard, In-Family, Cross-Family)

| Condition | Learnable (8) $\Delta D_{\text{AUC}}$ | Ultra-Hard (6) $S_{\text{final}}$ | In-Family $\Delta D_{\text{AUC}}$ | Cross-Family $\Delta D_{\text{AUC}}$ | Median $T_{50}$ Speedup |
|---|---:|---:|---:|---:|---:|
| **From Scratch** | +0.000 | 0.1% | -- | -- | 1.00x |
| **Easy-Only** | +0.000 | 4.5% | +0.025 | +0.004 | 1.35x |
| **Medium-Only** | +0.208 | 24.2% | +0.295 | +0.018 | 2.74x |
| **Hard-Only** | +0.290 | 30.6% | +0.478 | +0.116 | 2.41x |
| **Uniform Mix** | +0.060 | 11.2% | +0.003 | +0.099 | 1.78x |
| **Curriculum** | -0.005 | 0.8% | -0.029 | +0.024 | 1.28x |

## 3. Paired Sign-Flip Permutation Tests at 40M Steps

| Comparison | $N$ | $\Delta D_{\text{AUC}}$ (95% CI) | $p$ ($D_{\text{AUC}}$) | $\Delta S_{\text{final}}$ (95% CI) | $p$ ($S_{\text{final}}$) |
|---|---:|---:|---:|---:|---:|
| Easy-Only vs From Scratch | 14 | +0.008 [-0.051, +0.059] | 0.779 | -1.2% [-12.5%, +7.8%] | 0.844 |
| Medium-Only vs From Scratch | 14 | +0.196 [+0.064, +0.335] | 0.023* | +16.0% [+0.9%, +33.7%] | 0.121 |
| Hard-Only vs From Scratch | 14 | +0.271 [+0.120, +0.440] | 0.009** | +23.4% [+5.6%, +42.8%] | 0.032* |
| Uniform Mix vs From Scratch | 14 | +0.051 [-0.024, +0.125] | 0.203 | +5.3% [-7.7%, +20.5%] | 0.488 |
| Curriculum vs From Scratch | 14 | -0.002 [-0.045, +0.039] | 0.933 | -3.7% [-13.9%, +4.8%] | 0.531 |
| Hard-Only vs Easy-Only | 14 | +0.263 [+0.127, +0.410] | <0.001*** | +24.7% [+7.4%, +44.3%] | 0.008** |
| Curriculum vs Uniform Mix | 14 | -0.053 [-0.104, -0.003] | 0.078 | -9.1% [-20.2%, +1.3%] | 0.188 |
