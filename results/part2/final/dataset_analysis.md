# Dataset-level analysis

## dtd (natural)

- Best at 1000: LoRA.
- Best at 50: Adapter.
- Smallest mean loss across reduced budgets: Adapter+AOFT*.
- LoRA-family gains at 500/250/100/50: 1.684, 1.312, -0.957, 0.230 points.
- Adapter-family gains at 500/250/100/50: -0.585, 2.128, -0.638, -0.372 points.
- AOFT gain grows toward 50 examples: LoRA False; Adapter True.

## eurosat (specialized)

- Best at 1000: LoRA.
- Best at 50: LoRA.
- Smallest mean loss across reduced budgets: LoRA.
- LoRA-family gains at 500/250/100/50: -1.475, -6.389, -16.451, -19.043 points.
- Adapter-family gains at 500/250/100/50: -1.204, -1.901, -7.463, -9.728 points.
- AOFT gain grows toward 50 examples: LoRA False; Adapter False.

## clevr_count (structured)

- Best at 1000: LoRA.
- Best at 50: LoRA.
- Smallest mean loss across reduced budgets: Adapter+AOFT*.
- LoRA-family gains at 500/250/100/50: -0.829, -7.378, -0.769, 1.940 points.
- Adapter-family gains at 500/250/100/50: 1.429, -0.296, 3.084, 5.198 points.
- AOFT gain grows toward 50 examples: LoRA True; Adapter True.
