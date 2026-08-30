# Scientific validation-only reselection

Status: **PASS**

- New tuning runs: 44 / 44 valid
- Pairs checked: 64
- Expanded-search pairs: 11
- Hyperparameter selections changed: 21
- Test data used for selection: no

| Dataset | Method | Old candidate | New candidate | Old final val | New final val | Changed |
|---|---|---:|---:|---:|---:|---|
| caltech101 | adapter | 0 | 0 | 97.000 | 97.000 | no |
| caltech101 | adapter_aoft_star | 0 | 0 | 97.000 | 97.000 | no |
| caltech101 | lora | 1 | 1 | 97.000 | 97.000 | no |
| caltech101 | lora_aoft | 0 | 0 | 97.500 | 97.500 | no |
| cifar | adapter | 0 | 0 | 88.500 | 88.500 | no |
| cifar | adapter_aoft_star | 0 | 0 | 88.000 | 88.000 | no |
| cifar | lora | 0 | 0 | 87.500 | 87.500 | no |
| cifar | lora_aoft | 1 | 0 | 83.000 | 85.500 | yes |
| clevr_count | adapter | 0 | 3 | 77.500 | 81.000 | yes |
| clevr_count | adapter_aoft_star | 0 | 4 | 59.000 | 72.000 | yes |
| clevr_count | lora | 0 | 3 | 74.500 | 80.000 | yes |
| clevr_count | lora_aoft | 0 | 4 | 65.000 | 75.500 | yes |
| clevr_dist | adapter | 1 | 4 | 61.500 | 62.500 | yes |
| clevr_dist | adapter_aoft_star | 0 | 2 | 56.500 | 58.500 | yes |
| clevr_dist | lora | 0 | 3 | 61.500 | 64.000 | yes |
| clevr_dist | lora_aoft | 0 | 0 | 59.500 | 59.500 | no |
| dsprites_loc | adapter | 1 | 0 | 83.000 | 84.500 | yes |
| dsprites_loc | adapter_aoft_star | 0 | 1 | 77.500 | 78.000 | yes |
| dsprites_loc | lora | 1 | 1 | 85.000 | 85.000 | no |
| dsprites_loc | lora_aoft | 0 | 0 | 83.500 | 83.500 | no |
| dsprites_ori | adapter | 1 | 1 | 60.500 | 60.500 | no |
| dsprites_ori | adapter_aoft_star | 1 | 0 | 55.000 | 55.000 | yes |
| dsprites_ori | lora | 0 | 0 | 53.500 | 53.500 | no |
| dsprites_ori | lora_aoft | 1 | 1 | 53.500 | 53.500 | no |
| dtd | adapter | 0 | 0 | 65.000 | 65.000 | no |
| dtd | adapter_aoft_star | 0 | 0 | 65.000 | 65.000 | no |
| dtd | lora | 0 | 0 | 67.000 | 67.000 | no |
| dtd | lora_aoft | 0 | 0 | 66.000 | 66.000 | no |
| eurosat | adapter | 0 | 0 | 97.500 | 97.500 | no |
| eurosat | adapter_aoft_star | 0 | 0 | 96.000 | 96.000 | no |
| eurosat | lora | 0 | 0 | 97.000 | 97.000 | no |
| eurosat | lora_aoft | 0 | 1 | 96.000 | 96.500 | yes |
| kitti | adapter | 1 | 1 | 81.000 | 81.000 | no |
| kitti | adapter_aoft_star | 1 | 1 | 82.000 | 82.000 | no |
| kitti | lora | 1 | 2 | 48.500 | 81.500 | yes |
| kitti | lora_aoft | 0 | 0 | 81.500 | 81.500 | no |
| oxford_flowers102 | adapter | 1 | 1 | 100.000 | 100.000 | no |
| oxford_flowers102 | adapter_aoft_star | 0 | 0 | 100.000 | 100.000 | no |
| oxford_flowers102 | lora | 0 | 1 | 99.500 | 100.000 | yes |
| oxford_flowers102 | lora_aoft | 0 | 0 | 100.000 | 100.000 | no |
| oxford_iiit_pet | adapter | 1 | 1 | 94.000 | 94.000 | no |
| oxford_iiit_pet | adapter_aoft_star | 0 | 1 | 92.500 | 93.500 | yes |
| oxford_iiit_pet | lora | 0 | 1 | 90.500 | 91.500 | yes |
| oxford_iiit_pet | lora_aoft | 0 | 0 | 93.000 | 93.000 | no |
| patch_camelyon | adapter | 1 | 1 | 87.000 | 87.000 | no |
| patch_camelyon | adapter_aoft_star | 1 | 1 | 87.000 | 87.000 | no |
| patch_camelyon | lora | 0 | 0 | 87.500 | 87.500 | no |
| patch_camelyon | lora_aoft | 1 | 1 | 86.000 | 86.000 | no |
| smallnorb_azi | adapter | 1 | 3 | 18.500 | 21.000 | yes |
| smallnorb_azi | adapter_aoft_star | 0 | 5 | 18.000 | 19.000 | yes |
| smallnorb_azi | lora | 1 | 5 | 16.500 | 27.500 | yes |
| smallnorb_azi | lora_aoft | 0 | 0 | 15.500 | 15.500 | no |
| smallnorb_ele | adapter | 1 | 0 | 42.500 | 42.500 | yes |
| smallnorb_ele | adapter_aoft_star | 0 | 0 | 43.000 | 43.000 | no |
| smallnorb_ele | lora | 1 | 1 | 45.500 | 45.500 | no |
| smallnorb_ele | lora_aoft | 1 | 1 | 45.500 | 45.500 | no |
| sun397 | adapter | 0 | 0 | 50.000 | 50.000 | no |
| sun397 | adapter_aoft_star | 1 | 1 | 54.500 | 54.500 | no |
| sun397 | lora | 0 | 0 | 51.000 | 51.000 | no |
| sun397 | lora_aoft | 0 | 1 | 49.000 | 49.500 | yes |
| svhn | adapter | 0 | 0 | 83.500 | 83.500 | no |
| svhn | adapter_aoft_star | 0 | 0 | 80.500 | 80.500 | no |
| svhn | lora | 1 | 1 | 81.000 | 81.000 | no |
| svhn | lora_aoft | 0 | 0 | 83.500 | 83.500 | no |
