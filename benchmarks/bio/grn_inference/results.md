# Feature 1 Benchmark: GRN Inference (`grnboost2` & `genie3`) on DREAM5

- **CPU**: `Intel(R) Core(TM) Ultra 9 285K` (24 threads)
- **GPU**: `NVIDIA GeForce RTX 5090`
- **Reference**: `aertslab/arboreto` (`LocalCluster(n_workers=24)`)

| Dataset | Method | `arboreto` AUROC / AUPR | Falcata CPU AUROC / AUPR | Falcata CUDA AUROC / AUPR | Top-100k Overlap | `arboreto` (s) | Falcata CPU (s) | Falcata CUDA (s) | CUDA Speedup |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `DREAM5_net1_in_silico` | `grnboost2` | 0.8385 / 0.3453 | 0.8360 / 0.3408 | 0.8356 / 0.3402 | 0.821 | 172.46 | 16.39 | 37.06 | **4.65x** |
| `DREAM5_net1_in_silico` | `genie3_rf` | 0.8302 / 0.2938 | 0.8221 / 0.3077 | 0.8221 / 0.3077 | 0.820 | 546.13 | 99.73 | 283.99 | **1.92x** |
| `DREAM5_net3_e_coli` | `grnboost2` | 0.6834 / 0.1111 | 0.6887 / 0.1077 | 0.6887 / 0.1070 | 0.845 | 836.64 | 80.51 | 200.77 | **4.17x** |
| `DREAM5_net4_s_cerevisiae` | `grnboost2` | 0.5475 / 0.0232 | 0.5456 / 0.0232 | 0.5461 / 0.0233 | 0.791 | 718.66 | 83.90 | 251.37 | **2.86x** |
