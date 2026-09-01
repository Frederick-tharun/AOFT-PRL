# Parameter efficiency

| family | baseline_method | aoft_method | baseline_peft_parameters | aoft_peft_parameters | absolute_reduction | percentage_reduction | head_parameters_note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA | lora | lora_aoft | 294912 | 36864 | 258048 | 87.5000 | dataset-dependent classification head is reported separately in all_runs.csv |
| Adapter | adapter | adapter_aoft_star | 156768 | 18528 | 138240 | 88.1813 | dataset-dependent classification head is reported separately in all_runs.csv |
