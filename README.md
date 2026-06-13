## About

This repository contains the implementation of **wav2tok 2.0**, a scalable alignment-aware speech tokenizer for efficient query-by-example spoken term detection.

Learning discrete speech representations that preserve similarity across variable-length utterances is central to query-by-example spoken term detection (QbE-STD). 

wav2tok 2.0 reformulates wav2tok using the **BEST-STD** backbone. It employs staged training: first learning discriminative, speaker-invariant representations using contrastive learning and vector quantization, and then enforcing pairwise token consistency using a CTC alignment loss together with a DTW-aligned framewise prediction objective with adaptive weighting.


> Paper: [**wav2tok 2.0: Scalable Audio Tokenization via Explicit Pairwise Token Alignment for Efficient Audio Retrieval**]()
> Accepted at **INTERSPEECH 2026**



## Setup

#### Environment Setup (using uv)

This project uses **uv** for fast and reproducible Python environment management.

1. Install uv

**macOS/Linux**
```bash
curl -Ls https://astral.sh/uv/install.sh | sh
```

**Using pip**

```bash
pip install uv
```


#### Clone the Repository
```sh
git clone https://github.com/madhavlab/wav2tok.git
cd wav2tok
```




## Usage


### Stage-wise Training

Training is performed in **two stages**.

#### Stage 1 — Contrastive-only pretraining

Train the model using only the contrastive objective.

1. Open `configs/main.yaml`.
2. Set:

```yaml
use_ctc_loss: false
use_pairwise_loss : False 
```

Run training:

```bash
cd src/
uv run main.py --ckpt_dir /path/to/savedir
```

---

### Stage II — CTC + Pairwise Alignment Training

In the second stage, wav2tok 2.0 enforces pairwise token consistency using the standard CTC alignment loss together with the proposed DTW-aligned framewise pairwise prediction objective.

1. Open:

```bash
configs/main.yaml
```

2. Set:

```yaml
use_ctc_loss: true
use_pairwise_loss: true
```

3. Run training, optionally resuming from the Stage I checkpoint:

```bash
uv run main.py --ckpt_dir /path/to/savedir
```

In this stage, the model is optimized jointly using:

* the contrastive objective,
* the standard CTC alignment loss,
* and the proposed DTW-aligned pairwise prediction loss.


### Search and Demo 

To create the database, build the index, and perform retrieval:
```sh
uv run std_demo.py
```

For a demonstration of word tokenization, check the following Jupyter Notebook:

```sh
demo/word_tokenization.ipynb
```


## Datasets 

- **Dataset**: [LibriSpeech Word Alignments](https://github.com/CorentinJ/librispeech-alignments)

## Citation

If you find our work useful, please cite:
```sh
@inproceedings{banerjee2023wav2tok,
 title={wav2tok: Deep Sequence Tokenizer for Audio Retrieval},
 author={Banerjee, Adhiraj and Arora, Vipul},
 booktitle={The Eleventh International Conference on Learning Representations},
 year={2023}
 }

```


## Acknowledgments
The code in this project is adapted or modifed from the following projects:
- [BEST-STD](https://github.com/anupsingh15/BEST-STD) [MIT License]
- [wav2tok](https://github.com/adhiraj69/wav2tokICLR) [AFL License]

