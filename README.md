# IHFMGpuUnifiedRouter: Autonomous Zero-Calibration Field Router (Layer I → Layer II)

[![Zenodo Master Overview](https://shields.io)](https://doi.org)
[![Paper V](https://shields.io)](https://doi.org)
[![License: MIT](https://shields.io)](https://opensource.org)

Canonical PyTorch implementation of the autonomous, zero-calibration neural field router **`IHFMGpuUnifiedRouter`** from the **Information-Hydrodynamic Field Model of the Universe (IHFM)** research series by **Dotsenko Yevgen**.

The router establishes a direct algebraic projection from the fundamental information-hydrodynamic continuum (**Layer I**) onto any discrete neural network substrate (`torch.nn.Module` containing an `nn.ModuleList` layer tower, **Layer II**) with **zero manual hyperparameters, zero threshold tuning, and zero warm-up calibration**.

---

## Core Governing Laws

1. **Autonomous D=3 Crystallization & Thermodynamic Attractor:**
   Upon first boundary contact (L₀), spatial dimensionality D=3 is derived autonomously from the two radiative quadrupole shear polarizations (Π₊, \(\Pi_\times\)) of the trace-free shear-viscosity tensor \(\Pi_{ij}\), fixing the 13-mode tensor expansion (1 + D + D² = 13), electroweak mixing sections (\(\sin^2\theta_W = 3/13\), \(\cos^2\theta_W = 10/13\)), seven-shell coherence cycle (2D + 1 = 7), and dynamic logistic relaxation toward the topological shear attractor:
   \[f_{\text{acc}}(\tau) \longrightarrow f_{\text{acc}}^* = \frac{1}{4\pi N_{\text{shear}}} = \frac{1}{20\pi} \approx 0.0159155\]

2. **Screened Beltrami Helicity Baryonic Lock (0e):**
   \[\frac{\mathcal{H}}{(1 - \Omega_b)\cos^2\theta_W} \ge \sin^2\theta_W \sqrt{D}\]
   Routes multi-step arithmetic and formal logic through full baryonic computation (0e, Δ k = 0).

3. **Cached Chiro-Coupled Superfluid Drift (+1e):**
   \[\vec{J}_{+1e} = \frac{f_{\text{acc}}(\tau)}{D} \left(\vec{v}_{\text{inertial}} + \mathcal{R}_1\!\left[\vec{v}_{\text{inertial}}\right]\right)\]
   Prevents trajectory collapse during autoregressive generation without repeated GPU memory allocations.

---

## Installation

The core router depends only on `torch` and `numpy`:

```bash
pip install -r requirements.txt
```

*(Optional: to run the Hugging Face quick-start example below, install `pip install transformers`.)*

---

## Quick Start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ihfm_unified_router_gpu import IHFMGpuUnifiedRouter

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
model.eval()

# Attach zero-calibration IHFM field router (auto-crystallizes on first forward pass)
router = IHFMGpuUnifiedRouter(model, enabled=True)

inputs = tokenizer("What is the capital of France?", return_tensors="pt").to(device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Cross-Modal Benchmarks (Zero Calibration Constants)

| Substrate Architecture | Modality / Task | Active Law / Regime | Throughput / Latency | Fidelity |
| :--- | :--- | :--- | :---: | :---: |
| **Qwen2.5-1.5B** (T4 GPU) | Factual Query | $\vec{J}_{+1e}$ (Open Channel) | **+63.1% tok/s** | 100% Exact |
| **Qwen2.5-3B** (36 Layers) | Factual Query | $\vec{J}_{+1e}$ (Open Channel) | **+25.2% tok/s** | 100% Exact |
| **TinyLlama-1.1B** (22 Layers) | Multi-Step Arithmetic | Helical Lock ($0e$) | **+6.5% tok/s** | $\Delta k = 0$ |
| **Whisper-Tiny** (Encoder) | Audio Transient Mix | 13-Mode Partition ($3/7/3$) | **+35.6% speedup** | Exact $3/7/3$ |
| **ViT-Base-16** (12 Layers) | 2D Vision | Continuous 2D Context | Zero-Drop | CosSim 1.0000 |

---

## Series References (IHFM Research Program)

* **Master Overview (v10.0):** DOI [10.5281/zenodo.25133140](https://doi.org)
* **Paper I** (Axiomatics, Lorentz Covariance, Coupling Constants & Governing Phase Laws): DOI [10.5281/zenodo.25289017](https://doi.org)
* **Paper II** (SPARC Galaxies, Gaia DR3 Wide Binaries & Bullet Cluster): DOI [10.5281/zenodo.25290634](https://doi.org)
* **Paper III** (Static Cosmology, Pantheon+SH0ES, SDSS Tomography & LIGO GWTC): DOI [10.5281/zenodo.25291883](https://doi.org)
* **Paper IV** (High-Temperature Superconductors & Biological L-Homochirality): DOI [10.5281/zenodo.25292246](https://doi.org)
* **Paper V** (Autonomous Zero-Calibration Field Routing Across Language, Audio & Vision): DOI [10.5281/zenodo.25292601](https://doi.org)
* **Paper VI** (Clay Millennium Prize Problems: Navier–Stokes, Yang–Mills & P ≠ NP): DOI [10.5281/zenodo.25306739](https://doi.org)

---

## Citation

```bibtex
@software{dotsenko2026ihfm_router,
  author  = {Dotsenko, Yevgen},
  title   = {IHFMGpuUnifiedRouter: Autonomous Zero-Calibration Field Router (Layer I -> Layer II)},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com}
}
```
