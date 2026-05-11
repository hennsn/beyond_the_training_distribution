# Beyond the Training Distribution: Mapping Generalization Boundaries in Neural Program Synthesis

**Henrik Voigt, Michael Habeck, Joachim Giesen**

*GECCO 2026* · [arXiv](https://arxiv.org/abs/2604.27551) · [ACM DL](https://doi.org/10.1145/3795101.3814681)

---

![Teaser](assets/fig_syntax_semantic_representation.svg)

*Figure: Illustration of the semantic and syntactic program representations used to construct out-of-distribution test sets.*

---

## Overview

This repository contains the full code for reproducing the experiments from the paper. We study how well Transformer-based neural program synthesizers generalize beyond their training distribution. Concretely, we train a model that, given a set of input–output point pairs `(x, y)`, generates a symbolic mathematical program in prefix notation that fits those points. We then construct two principled types of out-of-distribution test sets based on **density generalization** and **support generalization** and measure pass@k on each.

![Overview](assets/generalization_fig.svg)

### Architecture

The model consists of two jointly trained components:

- **PointEncoder** — a Transformer encoder that reads the input–output points, sorts them by magnitude, squashes them via tanh, and produces contextualized point embeddings.
- **Language Model (LM)** — a causal Transformer decoder (Llama-style, with RMSNorm, SwiGLU FFN, RoPE, and grouped-query attention) that generates programs token-by-token, conditioned on the point embeddings produced by the PointEncoder.

Programs are expressed in **prefix (Polish) notation** over the primitive set `{add, mult, sin, cos, exp, log, inv, negative, square, sqrt}` with a single input variable `x_0`.

---

## Repository Structure

```
.
├── assets/                              # Figures
├── src/
│   ├── models/
│   │   ├── modeling_language_model.py   # Causal Transformer (LM)
│   │   └── modeling_point_encoder.py    # PointEncoder (bidirectional Transformer)
│   ├── libs/
│   │   └── zss.py                       # Zhang-Shasha tree-edit-distance
│   ├── abstraction_catalog.py           # Program library / abstraction management
│   ├── dataset.py                       # PyTorch IterableDataset (on-the-fly point sampling)
│   ├── expression_library.py            # Node library (operators, variables, constants)
│   ├── metrics.py                       # Evaluation metrics
│   ├── rmp_enumeration.py               # Exhaustive program enumeration
│   ├── sampling.py                      # Point sampling strategies
│   ├── tokenizer.py                     # BPE tokenizer wrapper for prefix programs
│   ├── tree.py                          # Prefix-notation tree parser and Node class
│   └── utils.py                         # I/O helpers, utilities
├── run_dataset_generation.py       # Step 1 — enumerate programs
├── run_dataset_preparation.py      # Step 2 — build semantic/syntactic splits
├── train_models.py                 # Step 3 — train PointEncoder + LM jointly
├── run_evaluation.py               # Step 4 — compute pass@k on test splits
└── run_qualitative_evaluation.py   # Qualitative analysis of generated programs
```

---

## Installation

We recommend Python ≥ 3.10 and a CUDA-capable GPU.

```bash
pip install torch torchvision torchaudio   # follow https://pytorch.org for your CUDA version
pip install numpy scipy scikit-learn pandas tqdm
pip install sympy xxhash joblib
pip install faiss-gpu                      # or faiss-cpu if no GPU is available
pip install tokenizers transformers
```

---

## Reproducing the Experiments

The pipeline has four sequential steps.

### Step 1 — Generate the Program Library

Exhaustively enumerate all executable symbolic programs up to a maximum complexity (default: 6 operations):

```bash
python run_dataset_generation.py \
    --max-ops 6 \
    --num-workers 48 \
    --timeout 600 \
    --output-dir ./datasets
```

This saves `datasets/program_library_all_executable_6.pkl`.

### Step 2 — Prepare Dataset Splits

Build semantic and syntactic out-of-distribution splits from the enumerated library and write `dataset_splits.json` alongside a `config.json` that all downstream scripts read:

```bash
python run_dataset_preparation.py \
    --input-dir ./datasets \
    --output-dir ./datasets
```

The script produces both an **interpolation** and an **extrapolation** test set for each split type (semantic / syntactic), using FAISS-accelerated k-NN density estimation and K-Means eccentricity scoring.

### Step 3 — Train the Model

Training is controlled by an experiment specification file. Place an `experiment_spec.py` in `checkpoints/` that defines an `experiment_spec` dictionary in the following form:

```python
experiment_spec = {
    "experiment_id": [
        {
            "exp_name":    "my_experiment",
            "device":      "cuda:0",
            "train_set":   "<split_name_from_dataset_splits.json>",
            "dim":         512,
            "n_heads":     8,
            "n_layers":    4,
            "multiple_of": 64,
            "batch_size":  128,
            "max_iters":   60000,
            "output_dir":  "./checkpoints",
            "dataset_dir": "./datasets",
            "training_done": False,
        }
    ]
}
```

Then launch training:

```bash
python train_models.py
```

Key default hyperparameters:

| Parameter | Default |
|---|---|
| Model dimension | 512 |
| Layers | 4 |
| Attention heads | 8 |
| Batch size | 32 |
| Max iterations | 60 000 |
| Learning rate | 3 × 10⁻⁴ (cosine decay with linear warm-up) |
| Points per function | 255 |

The best checkpoint (lowest validation loss) is saved to `checkpoints/<exp_name>_seed_<seed>/best_ckpt.pt`.

### Step 4 — Evaluate

Add an analogous `experiment_spec` with `evaluation_done: False` and a `test_sets` list to the spec file, then run:

```bash
python run_evaluation.py
```

The script computes **pass@1**, **pass@5**, and **pass@10** (using the unbiased estimator from Chen et al., 2021) with `n = 64` samples per problem by default, repeated over 5 independent runs. Results are written to `<run_dir>/results_pass_k_batch.csv`.

### Qualitative Evaluation

```bash
python run_qualitative_evaluation.py
```

Generates example predictions alongside ground-truth programs for manual inspection.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{voigt2026beyond,
  title     = {Beyond the Training Distribution: Mapping Generalization Boundaries in Neural Program Synthesis},
  author    = {Voigt, Henrik and Habeck, Michael and Giesen, Joachim},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference Companion (GECCO '26 Companion)},
  journal   = {arXiv preprint arXiv:2604.27551},
  year      = {2026},
  doi       = {10.1145/3795101.3814681}
}
```

---

## License

This project is licensed under the [Apache License 2.0](LICENSE).
