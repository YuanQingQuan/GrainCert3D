# Environment

The reported experiments used Python 3.13.0 on Windows with one RTX 4060 Laptop GPU (CUDA 12.6).

## CPU-only L0–L2

Only NumPy, SciPy, pytest, Matplotlib, scikit-image, h5py, PyMuPDF and python-pptx are needed. Install:

```bash
python -m pip install -r requirements.txt
```

`torch` is still needed if you run `tools/verify_release.py` with the model-parameter check or the unit tests that import training code; install a CPU wheel if you do not have CUDA. The `requirements.txt` pins the CUDA wheel used for the reported run.

## GPU L3–L4

Install the matching PyTorch wheel first (CUDA 12.6 build on the reporting machine):

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.13.0+cu126
python -m pip install -r requirements.txt
```

The scripts assert the frozen checkpoint hash and then call `torch.device("cuda")`; a CPU-only machine can still run L0–L2 from the shipped per-window arrays.

## Conda

`environment.yml` is a convenience sketch. If the pinned future versions are unavailable in your channels, relax the pins and use `pip-freeze-relevant.txt` as the reference.
