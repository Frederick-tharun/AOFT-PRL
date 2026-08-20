# Environment Notes

- Date: 2026-08-20
- Cluster: NHR@FAU TinyGPU
- Login-node environment: `tinyx`; no GPU allocation; system Python 3.12.3 at `/usr/bin/python3`
- Selected Python version: 3.12.3
- PyTorch version: 2.6.0+cu124
- torchvision version: 0.21.0+cu124
- timm version: 0.9.16
- NumPy version: 1.26.4
- SciPy version: 1.13.1
- Matplotlib version: 3.9.2
- Python/timm choice: Python 3.10 and 3.11 are unavailable directly and through modules. Python 3.12 is available, and pinned timm 0.9.16 declares Python 3.12 support while retaining `create_scheduler`, `NativeScaler`, and `model_parameters` at the import paths used by this repository.
- Environment creation commands:

  ```bash
  python3 -m venv .venv
  PYTHONNOUSERSITE=1 /apps/python/3.12-conda/bin/python -m pip --python .venv install pip==25.0.1
  ```

- Activation command: `source .venv/bin/activate`
