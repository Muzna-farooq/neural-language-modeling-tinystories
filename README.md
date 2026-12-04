
# Neural Language Modeling on TinyStories

## Project Overview

This project explores word-level neural language modeling using feedforward Neural N-Gram and Long Short-Term Memory (LSTM) architectures. The experiments investigate how context size and dropout-based regularization affect predictive performance, computational cost, and text generation quality.

Developed as part of the Deep Learning for NLP course in the M2 Data, Knowledge and Hybrid Artificial Intelligence programme at Université Paris-Saclay (2026–2027).

## Objectives

- Implement and evaluate five neural language models using PyTorch.
- Investigate the effect of increasing N-Gram context size.
- Explore word dropout and variational dropout in LSTM models.
- Compare models using perplexity and computational cost.
- Analyse generated text in terms of coherence, grammar, and repetition.

## Dataset

The experiments use the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories), available through Hugging Face.

The current notebook defines the following dataset configuration:

| Split | Number of stories |
|---|---:|
| Training | 100,000 |
| Validation | 5,000 |
| Testing | 5,000 |

Preprocessing includes whitespace tokenization, vocabulary construction, sequence encoding, padding, and special tokens (PAD, UNK, BOS, EOS).

The saved vocabulary contains 78,257 tokens.

## Model Architectures

| Model | Architecture |
|---|---|
| Neural N-Gram (Context 2) | Feedforward network with two-word context |
| Neural N-Gram (Context 4) | Feedforward network with four-word context |
| LSTM Baseline | Standard recurrent language model |
| LSTM Word Dropout | LSTM with input token replacement |
| LSTM Variational Dropout | LSTM with time-consistent dropout masks |

## Experimental Configuration

| Hyperparameter | Value |
|---|---|
| Embedding dimension | 64 |
| Hidden dimension | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Training epochs | 3 |
| N-Gram batch size | 256 |
| LSTM batch size | 4 |
| Dropout probability | 0.2 |
| Random seed | 42 |

## Experimental Results

Lower perplexity indicates better predictive performance.

| Model | Best Validation PPL | Test PPL |
|---|---:|---:|
| Neural N-Gram (Context 2) | 68.1926 | 71.2698 |
| Neural N-Gram (Context 4) | 65.3699 | 70.6929 |
| **LSTM Baseline** | **25.9765** | **26.1356** |
| LSTM Word Dropout | 28.1701 | 28.4334 |
| LSTM Variational Dropout | 29.2481 | 29.5013 |

Test perplexities correspond to the final training epoch.

### Test Perplexity Comparison

![Test Perplexity](Results/test_perplexity_comparison.png)

### Training Loss

![Training Loss](Results/training_loss.png)

### Training Perplexity

![Training Perplexity](Results/training_perplexity.png)

### Validation Perplexity

![Validation Perplexity](Results/validation_perplexity.png)

## Computational Cost

| Model | Training Time (seconds) | Test Time (seconds) |
|---|---:|---:|
| Neural N-Gram (Context 2) | 3180.09 | 21.81 |
| Neural N-Gram (Context 4) | 3302.18 | 21.62 |
| LSTM Baseline | 3060.31 | 20.34 |
| LSTM Word Dropout | 3068.66 | 20.67 |
| LSTM Variational Dropout | 3059.37 | 20.36 |

Training times represent three epochs.

## Text Generation

All five models were evaluated using greedy decoding with the initial prompt:

> Once upon a time

The generated sequences were examined for grammatical consistency, narrative coherence, repetition, and context retention.

The complete generated examples are available in [generated_text_examples.csv](Results/generated_text_examples.csv).

## Key Findings

- The baseline LSTM achieved the lowest recorded test perplexity.
- Increasing the N-Gram context size from two to four produced a modest improvement.
- Neither dropout variant improved test perplexity relative to the baseline within three epochs.
- The variational dropout model produced a comparatively coherent story in the selected generation example.
- Lower perplexity did not necessarily correspond to better qualitative generation in the observed examples.

## Repository Structure

    neural-language-modeling-tinystories/
    ├── DL4NLP Notebook.ipynb
    ├── Experimental Report.pdf
    ├── Results/
    │   ├── Training histories
    │   ├── Model comparison tables
    │   ├── Generated text examples
    │   └── Performance graphs
    ├── .gitignore
    └── README.md

## Technologies

- Python
- PyTorch
- Hugging Face Datasets
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook
- Kaggle GPU Environment

## Reproducibility and Limitations

The notebook contains the model implementations, training procedures, evaluation methods, and recorded experimental outputs.

Large model checkpoints are excluded from this repository.

The exact consistency of historical dataset splits across all five experiments could not be fully verified. Original preprocessing timings are also unavailable, and the cleaned notebook has not been independently executed end-to-end.

Consequently, the reported results should be interpreted as descriptive experimental observations rather than a fully controlled architectural comparison.

Future improvements include:

- Standardising dataset splits across all experiments.
- Selecting checkpoints using validation perplexity.
- Evaluating generation quality across multiple prompts.
- Recording complete preprocessing and computational costs.
- Performing an end-to-end reproducibility check.

## Experimental Report

The complete methodology, architectural details, experimental analysis, and discussion are available in the [Experimental Report](Experimental%20Report.pdf).

## Author

**Muzna Farooq**

M2 Data, Knowledge and Hybrid Artificial Intelligence

Université Paris-Saclay, France

Academic Year: 2026–2027
