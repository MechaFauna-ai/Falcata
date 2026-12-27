# Feature 7: Sub-Byte Features (1-bit, 2-bit, 4-bit) Benchmark Results

- **CPU**: Intel(R) Core(TM) Ultra 9 285K (24 threads)
- **GPU**: NVIDIA GeForce RTX 5090, 32607 MiB
- **Falcata**: `1.5.0` | **XGBoost**: `3.5.0`

## 1. Bitmask + Popcount 1-Bit Kernel Ablation (41,127 × 2,048, 100 trees)

| Device | Popcount ON (s) | Popcount OFF (s) | Speedup | Bit-Identical |
| --- | ---: | ---: | ---: | --- |
| CPU | 4.4028 | 4.2991 | 0.98× | True |
| CUDA | 0.1189 | 0.1027 | 0.86× | True |

## 2. Bioinformatics Workloads (Median of 5 Runs after Warm-Up)

### Morgan_Fingerprints_HIV_41kx2k (41,127 × 2,048)

| Method | E2E (s) | Train (s) | Host Bins (MiB) | Bytes/Val |
| --- | ---: | ---: | ---: | ---: |
| `falcata_1bit_packed_cpu` | 4.4312 | 4.4291 | 10.05 | 0.125 |
| `falcata_8bit_cpu` | 4.5248 | 4.4435 | 80.33 | 1.000 |
| `falcata_1bit_packed_cuda` | 0.1342 | 0.1068 | 10.05 | 0.125 |
| `falcata_8bit_cuda` | 0.2667 | 0.1939 | 80.33 | 1.000 |
| `xgboost_cpu` | 2.2704 | 1.8834 | — | 1.000 |
| `xgboost_cuda` | 0.6227 | 0.2343 | — | 1.000 |

### 1000G_chr22_PLINK_2.5kx50k (2,504 × 50,000)

| Method | E2E (s) | Train (s) | Host Bins (MiB) | Bytes/Val |
| --- | ---: | ---: | ---: | ---: |
| `falcata_plink_bed_2bit_cpu` | 16.7986 | 16.0489 | 30.14 | 0.250 |
| `falcata_plink_pgen_2bit_cpu` | 16.8498 | 16.1150 | 30.14 | 0.250 |
| `falcata_8bit_cpu` | 16.4238 | 16.0470 | 119.40 | 1.000 |
| `falcata_plink_bed_2bit_cuda` | 1.6322 | 0.8587 | 30.14 | 0.250 |
| `falcata_plink_pgen_2bit_cuda` | 1.6218 | 0.8428 | 30.14 | 0.250 |
| `falcata_8bit_cuda` | 1.1609 | 0.8494 | 119.40 | 1.000 |
| `xgboost_cpu` | 23.2740 | 22.6833 | — | 1.000 |
| `xgboost_cuda` | 2.1604 | 1.6087 | — | 1.000 |

### BVBRC_AMR_kmers_10kx20k (10,000 × 20,000)

| Method | E2E (s) | Train (s) | Host Bins (MiB) | Bytes/Val |
| --- | ---: | ---: | ---: | ---: |
| `falcata_1bit_packed_cpu` | 9.1311 | 8.9585 | 23.96 | 0.125 |
| `falcata_8bit_cpu` | 9.2529 | 9.0144 | 190.73 | 1.000 |
| `falcata_1bit_packed_cuda` | 0.5257 | 0.3360 | 23.96 | 0.125 |
| `falcata_8bit_cuda` | 0.6746 | 0.4748 | 190.73 | 1.000 |
| `xgboost_cpu` | 11.3520 | 10.4395 | — | 1.000 |
| `xgboost_cuda` | 1.5770 | 0.6773 | — | 1.000 |

### Mixed_GWAS_10kx10k2bit_plus_20cov (10,000 × 10,020)

| Method | E2E (s) | Train (s) | Host Bins (MiB) | Bytes/Val |
| --- | ---: | ---: | ---: | ---: |
| `falcata_mixed_auto_cpu` | 8.8159 | 8.5268 | 24.07 | 0.251 |
| `falcata_8bit_cpu` | 8.7781 | 8.5301 | 95.56 | 1.000 |
| `falcata_mixed_auto_cuda` | 0.4796 | 0.2263 | 24.07 | 0.251 |
| `falcata_8bit_cuda` | 0.4314 | 0.2380 | 95.56 | 1.000 |

## 3. Memory per Value & Largest Matrix Fitting on a 16 GB GPU (~13.5 GiB usable)

| Bit Width | Bytes/Value | Max Values (16 GB GPU) | Max Columns at 100k Rows | 100k × 1M Matrix (GB) | Fits on 16 GB GPU? |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1-bit | 0.125 | 115,964,116,992 | 1,159,641 | 12.5 | Yes |
| 2-bit | 0.250 | 57,982,058,496 | 579,820 | 25.0 | No |
| 4-bit | 0.500 | 28,991,029,248 | 289,910 | 50.0 | No |
| 8-bit | 1.000 | 14,495,514,624 | 144,955 | 100.0 | No |
