# Feature 9 Benchmark: Multi-Label & Multi-Output (`falcata.multilabel`)

- **CPU**: `Intel(R) Core(TM) Ultra 9 285K` (24 threads)
- **GPU**: `NVIDIA GeForce RTX 5090`
- **Reference**: `xgboost` `3.5.0`

| Dataset | Labels | Method | Micro-F1 | Macro-F1 | Macro-AP | Time (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `yeast_like_L14` | 14 | `falcata_fit_many_cpu` | 0.7462 | 0.7452 | 0.8318 | 0.561 |
| `yeast_like_L14` | 14 | `falcata_fit_many_cuda` | 0.7434 | 0.7424 | 0.8321 | 0.568 |
| `yeast_like_L14` | 14 | `falcata_chain_ens3_cuda` | 0.7680 | 0.7672 | 0.8608 | 1.420 |
| `yeast_like_L14` | 14 | `falcata_vector_leaf_cuda` | 0.7184 | 0.7172 | 0.8111 | 0.682 |
| `yeast_like_L14` | 14 | `xgboost_loop_cpu` | 0.7513 | 0.7507 | 0.8424 | 3.397 |
| `yeast_like_L14` | 14 | `xgboost_vector_leaf_cuda` | 0.7103 | 0.7086 | 0.7907 | 0.338 |
| `genbase_like_L27` | 27 | `falcata_fit_many_cpu` | 0.6733 | 0.6680 | 0.7384 | 0.507 |
| `genbase_like_L27` | 27 | `falcata_fit_many_cuda` | 0.6703 | 0.6654 | 0.7340 | 1.080 |
| `genbase_like_L27` | 27 | `falcata_chain_ens3_cuda` | 0.6980 | 0.6938 | 0.7611 | 2.952 |
| `genbase_like_L27` | 27 | `falcata_vector_leaf_cuda` | 0.6514 | 0.6468 | 0.7151 | 0.341 |
| `genbase_like_L27` | 27 | `xgboost_loop_cpu` | 0.6742 | 0.6702 | 0.7396 | 8.132 |
| `genbase_like_L27` | 27 | `xgboost_vector_leaf_cuda` | 0.6397 | 0.6328 | 0.7059 | 0.275 |
| `cafa_go_L10` | 10 | `falcata_fit_many_cpu` | — | — | — | 0.144 |
| `cafa_go_L10` | 10 | `falcata_fit_many_cuda` | — | — | — | 0.121 |
| `cafa_go_L100` | 100 | `falcata_fit_many_cpu` | — | — | — | 0.618 |
| `cafa_go_L100` | 100 | `falcata_fit_many_cuda` | — | — | — | 0.847 |
| `cafa_go_L1000` | 1000 | `falcata_fit_many_cpu` | — | — | — | 4.575 |
| `cafa_go_L1000` | 1000 | `falcata_fit_many_cuda` | — | — | — | 7.737 |
| `cafa_go_L5000` | 5000 | `falcata_fit_many_cuda` | — | — | — | 38.496 |
