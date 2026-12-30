# Equivariant surrogates for particle-laden flow: local course files

This is a standalone **educational reconstruction** of the files used by [Raul Valle's published e3nn companion course](https://www.raulv.dev/e3nn-course/intro.html). The original course helper directory was unavailable; these Python helpers were rebuilt from the equations, code cells and documented interfaces in the publicly posted lessons. They are **not** the original u1e3nn research implementation, nor are they a reproduction of the originally printed numerical examples. No private particle-resolved DNS data, model weights, or unpublished research files are included.

## Start here

Use Python 3.11 or 3.12 on a platform for which PyTorch 2.8 provides wheels. The clean installation and notebook tests reported here were run on Linux x86-64 CPU. [Browse the source on GitHub](https://github.com/Jibby2k1/Jibby2k1.github.io/tree/main/course) or [download only the course folder](https://www.raulv.dev/e3nn-course/downloads/course-source.zip).
Unzip the latter, or clone this public website repository and enter its `course/` folder. From that folder:

```sh
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/Windows x86 CPU (on macOS, skip this line and use the normal requirements install)
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_helpers.py
python make_notebooks.py
jupyter lab
```

Open `part0_setup/00_setup.ipynb` first. If working in an existing JupyterLab installation, choose the Python kernel from this virtual environment.  The corresponding published lesson in Markdown is preserved beside every generated notebook. Continue with Part I, II, III and V in the order shown on the live course site. Some chapters are explicitly unfinished in the original course; this package does not invent those lessons.

The notebook converter keeps the lesson code, replaces unpublished raw interactive-demo includes with links, points figures/videos and references to the online book, fixes local lesson links, and makes the moved-particle example in Lesson 05b choose a collision-free distance for the reconstructed random geometry. The online book remains the authoritative presentation, including interactive demos, references and published figures. The original book's `jupyter-book build course/` instructions are not supported by this reconstruction; its raw demo fragments and original bibliography were not recovered.

## What was checked

The quick CPU smoke test checks the surface-averaged field condition, exact fixed-point solution, O(3) equivariance and permutation invariance, PyTorch/e3nn parameter-copy parity, attention against PyTorch SDPA, fully masked rows, shielding against an independent NumPy calculation, and a short training run. Exact mathematical comparisons are expected to agree in float64; seeded particle layouts, learned weights, plots, speed timings and empirical R² values can differ from the published originals. Some empirical assertion thresholds in the longer notebooks describe the author's original experiments, and are not guaranteed to pass on newly reconstructed data. See [AUDIT.md](AUDIT.md) for the exact validation scope and limitations. For now, use this as a runnable learning companion, not a reproduction artifact for the research paper.

The underlying published Markdown comes from commit `9f71388c67084c9055896acc509a272ebadf451b` of the website repository, with subsequent corrections documented in `AUDIT.md`. All helper code was reconstructed independently. The official [online bibliography](https://www.raulv.dev/e3nn-course/appendix/references.html) is authoritative.
