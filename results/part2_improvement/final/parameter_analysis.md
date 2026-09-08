# CR-AOFT parameter analysis

| family | vanilla_method | vanilla_peft_parameters | original_aoft_method | original_aoft_peft_parameters | cr_aoft_peft_parameters | extra_trainable_parameters | reduction_vs_vanilla_percent | unchanged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA | lora | 294912 | lora_aoft | 36864 | 36864 | 0 | 87.5000 | True |
| Adapter | adapter | 156768 | adapter_aoft_star | 18528 | 18528 | 0 | 88.1813 | True |
