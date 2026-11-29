| Nhóm | Biến thể | WD | Seed | Nguồn | Nhóm (mean ± std) | Bài báo | Sai khác |
|---|---|---|---|---|---|---|---|
| A ERM | erm | 0.0001 | 1 | 3.8 | 5.42 | 5.53 | -2.1% |
| A ERM | erm | 0.0005 | 1 | 3.8 | 5.55 | 5.18 | +7.2% |
| B mixup | mixup | 0.0001 | 1 | 3.8 | 4.36 | 4.24 | +2.7% |
| B mixup | mixup | 0.0005 | 1 | 3.8 | 4.59 | 4.68 | -1.9% |
| B mixup | mixup_ac_knn | 0.0001 | 1 | 3.8 | 4.94 | 4.98 | -0.8% |
| B mixup | mixup_ac_knn | 0.0005 | 1 | 3.8 | 5.50 | 5.26 | +4.5% |
| C trộn ẩn | latent_l1 | 0.0001 | 1 | 3.8 | 4.64 | 4.44 | +4.5% |
| C trộn ẩn | latent_l1 | 0.0005 | 1 | 3.8 | 4.84 | 4.51 | +7.3% |
| C trộn ẩn | latent_l2 | 0.0001 | 1 | 3.8 | 4.67 | 4.56 | +2.5% |
| C trộn ẩn | latent_l2 | 0.0005 | 1 | 3.8 | 4.96 | 4.61 | +7.6% |
| C trộn ẩn | latent_l3 | 0.0001 | 1 | 3.8 | 5.51 | 5.39 | +2.2% |
| C trộn ẩn | latent_l3 | 0.0005 | 1 | 3.8 | 5.45 | 5.55 | -1.8% |
| C trộn ẩn | latent_l4 | 0.0001 | 1 | 3.8 | 5.27 | 5.95 | -11.3% |
| C trộn ẩn | latent_l4 | 0.0005 | 1 | 3.8 | 5.34 | 5.43 | -1.7% |
| C trộn ẩn | latent_l5 | 0.0001 | 1 | 3.8 | 5.39 | 5.39 | -0.1% |
| C trộn ẩn | latent_l5 | 0.0005 | 1 | 3.8 | 5.31 | 5.15 | +3.1% |
| D chỉ trộn input | input_ac_knn | 0.0001 | 1 | 3.8 | 5.90 | 5.43 | +8.7% |
| D chỉ trộn input | input_ac_knn | 0.0005 | 1 | 3.8 | 6.29 | 5.48 | +14.7% |
| D chỉ trộn input | input_ac_rp | 0.0001 | 1 | 3.8 | 5.15 | 5.17 | -0.4% |
| D chỉ trộn input | input_ac_rp | 0.0005 | 1 | 3.8 | 5.76 | 5.72 | +0.8% |
| D chỉ trộn input | input_sc_knn | 0.0001 | 1 | 3.8 | 5.51 | 5.45 | +1.2% |
| D chỉ trộn input | input_sc_knn | 0.0005 | 1 | 3.8 | 7.01 | 5.52 | +26.9% |
| D chỉ trộn input | input_sc_rp | 0.0001 | 1 | 3.8 | 4.94 | 5.23 | -5.4% |
| D chỉ trộn input | input_sc_rp | 0.0005 | 1 | 3.8 | 5.75 | 5.55 | +3.7% |
| E label smoothing | ls_0.05 | 0.0001 | 1 | 3.8 | 5.14 | 5.25 | -2.1% |
| E label smoothing | ls_0.05 | 0.0005 | 1 | 3.8 | 4.96 | 5.02 | -1.2% |
| E label smoothing | ls_0.1 | 0.0001 | 1 | 3.8 | 5.31 | 5.33 | -0.4% |
| E label smoothing | ls_0.1 | 0.0005 | 1 | 3.8 | 5.09 | 5.17 | -1.5% |
| E label smoothing | ls_0.2 | 0.0001 | 1 | 3.8 | 5.21 | 5.34 | -2.5% |
| E label smoothing | ls_0.2 | 0.0005 | 1 | 3.8 | 5.07 | 5.06 | +0.2% |
| F trộn input + LS | input_ls_0.05 | 0.0001 | 1 | 3.8 | 5.04 | 5.02 | +0.4% |
| F trộn input + LS | input_ls_0.05 | 0.0005 | 1 | 3.8 | 5.33 | 5.4 | -1.3% |
| F trộn input + LS | input_ls_0.1 | 0.0001 | 1 | 3.8 | 5.14 | 5.08 | +1.2% |
| F trộn input + LS | input_ls_0.1 | 0.0005 | 1 | 3.8 | 5.16 | 5.09 | +1.4% |
| F trộn input + LS | input_ls_0.2 | 0.0001 | 1 | 3.8 | 5.06 | 4.98 | +1.7% |
| F trộn input + LS | input_ls_0.2 | 0.0005 | 1 | 3.8 | 5.34 | 5.06 | +5.6% |
| F trộn input + LS | input_ls_0.4 | 0.0001 | 1 | 3.8 | 5.07 | 5.25 | -3.4% |
| F trộn input + LS | input_ls_0.4 | 0.0005 | 1 | 3.8 | 5.35 | 5.39 | -0.6% |
| G nhiễu Gauss | noise_0.05 | 0.0001 | 1 | 3.8 | 5.76 | 5.53 | +4.2% |
| G nhiễu Gauss | noise_0.05 | 0.0005 | 1 | 3.8 | 5.52 | 5.04 | +9.4% |
| G nhiễu Gauss | noise_0.1 | 0.0001 | 1 | 3.8 | 5.87 | 6.41 | -8.3% |
| G nhiễu Gauss | noise_0.1 | 0.0005 | 1 | 3.8 | 6.18 | 5.86 | +5.5% |
| G nhiễu Gauss | noise_0.2 | 0.0001 | 1 | 3.8 | 7.15 | 7.16 | -0.2% |
| G nhiễu Gauss | noise_0.2 | 0.0005 | 1 | 3.8 | 7.12 | 7.24 | -1.6% |
