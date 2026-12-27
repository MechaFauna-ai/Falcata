# Feature 12: Iterative Random Forests (iRF) & Generalized RIT Benchmark

> **Data:** every dataset here is simulated, including `Enhancer_Motifs`, which is not the *Drosophila* enhancer dataset.

- **CPU:** Intel(R) Core(TM) Ultra 9 285K (24 cores)
- **GPU:** NVIDIA GeForce RTX 5090, 32607 MiB
- **Falcata:** `1.5.0` | **Reference:** scikit-learn `1.9.1` (24 cores, Basu et al. 2018 iRF+gRIT)
- **Settings:** `n_iter=4`, `n_estimators=150`, `max_depth=8`, `n_bootstrap=20`, `n_rit_trees=300`, `rit_depth=5`, median of 5 runs after warm-up.

| Dataset | Planted | Ref CPU (s) | Ref Stability | Falcata CPU (s) | Falcata CPU Stab | Falcata CUDA (s) | Falcata CUDA Stab | CUDA vs Ref |
|---|---|---:|---|---:|---|---:|---|---:|
| AND_order2_800x40 | `0_1` | 9.808 | `{'0_1': 1.0}` | 0.464 | `{'0_1': 1.0}` | 1.671 | `{'0_1': 1.0}` | **5.9x** |
| AND_order3_1000x40 | `0_1_2` | 9.855 | `{'0_1_2': 0.65}` | 0.602 | `{'0_1_2': 1.0}` | 1.735 | `{'0_1_2': 1.0}` | **5.7x** |
| AND_order4_1200x40 | `0_1_2_3` | 9.966 | `{'0_1_2_3': 0.1}` | 0.841 | `{'0_1_2_3': 1.0}` | 1.920 | `{'0_1_2_3': 1.0}` | **5.2x** |
| AND_order5_1500x40 | `0_1_2_3_4` | 9.590 | `{'0_1_2_3_4': 0.0}` | 1.054 | `{'0_1_2_3_4': 1.0}` | 2.032 | `{'0_1_2_3_4': 1.0}` | **4.7x** |
| XOR_order2_1000x40 | `0_1` | 9.945 | `{'0_1': 0.0}` | 0.938 | `{'0_1': 1.0}` | 1.782 | `{'0_1': 1.0}` | **5.6x** |
| Enhancer_Motifs_1200x80 | `0_1_2,3_4` | 10.064 | `{'0_1_2': 0.0, '3_4': 0.2}` | 1.261 | `{'0_1_2': 0.85, '3_4': 1.0}` | 2.013 | `{'0_1_2': 0.85, '3_4': 1.0}` | **5.0x** |
