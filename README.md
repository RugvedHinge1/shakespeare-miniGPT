# Shakespeare miniGPT

A character-level language model (miniGPT) built from scratch in PyTorch, inspired by OpenAI's GPT-2/GPT-3 and Andrej Karpathy's *nanoGPT* tutorials. 

Unlike traditional character-based RNNs (Recurrent Neural Networks), which process sequences sequentially and struggle with long-range dependencies, this project implements a decoder-only **Transformer** architecture. The model is trained on the works of William Shakespeare (`input.txt`) to generate text in a Shakespearean style.

---

## 📖 Theoretical Foundation & Reference Paper

This implementation is based on the seminal paper that introduced the Transformer architecture:
* **Paper Title**: *"Attention Is All You Need"* (Vaswani et al., 2017)
* **Authors**: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
* **Link**: [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)

---

## 🧠 Model Architecture & Key Concepts

This repository contains an interactive step-by-step development of a multi-layer Decoder-only Transformer model (`miniGPT`). Here are the core architectural components implemented from scratch:

1. **Character-level Tokenization**: Instead of words, the model uses a character-level vocabulary (typically ~65 unique characters in Shakespeare's corpus). It encodes text into integer tokens and decodes integer sequences back into readable text.
2. **Multi-Head Self-Attention**: Rather than focusing on a single aspect of the context, multiple attention heads run in parallel to attend to different parts of the input sequence.
3. **Causal Masking**: A triangular mask (`tril`) is registered to prevent the attention heads from "looking into the future." Tokens can only attend to previous tokens in the sequence.
4. **Feedforward Neural Networks**: A standard MLP/Linear layer block that adds non-linearities and processes features after the attention communication step.
5. **Residual Connections**: Crucial for training deep neural networks. Residual pathways allow gradients to flow backwards through the network without getting diminished, stabilizing the training process.
6. **Layer Normalization**: Applied before self-attention and feedforward blocks (Pre-LN style) to maintain stable activation scales throughout deep layers.

### Transformer vs. Character-Based RNN

| Feature | Character-Based RNN (e.g., LSTM/GRU) | Shakespeare miniGPT (Transformer Decoder) |
|---|---|---|
| **Sequence Processing** | Sequential (step-by-step). Time complexity scales with sequence length $T$. | Parallel. All tokens are processed concurrently during training. |
| **Context Length** | Struggles with long-range context due to vanishing/exploding gradients. | Can access any token in the block size directly via self-attention. |
| **Computation** | Hard to parallelize effectively across GPU cores. | Highly optimized for parallel computation on modern GPUs. |
| **Attention Mechanism** | Optional (rarely used in classic RNNs). | **Core mechanism**: Direct routing of information between token positions. |

---

## 🛠️ Project Structure

* `shakespeare miniGPT.ipynb`: The main interactive Jupyter notebook that walks through the step-by-step development of the GPT model, starting from a simple Bigram baseline model and scaling up to the final deep Transformer decoder.
* `README.md`: Project documentation and architecture details.

---

## 🚀 How to Run

### 1. Installation
To run the notebook, you need PyTorch and Jupyter installed. You can install PyTorch according to your system specs:

```bash
# CPU / Standard installation
pip install torch jupyter

# GPU-accelerated (CUDA 12.1)
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. Download the Dataset
You need to place `input.txt` (Shakespeare dataset) in the project directory. You can download it using Python or curl:
```bash
curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

### 3. Open the Notebook
Launch Jupyter Notebook and run the cells in order:
```bash
jupyter notebook "shakespeare miniGPT.ipynb"
```

---

## 📊 Model Hyperparameters

* `batch_size = 16` (Number of independent sequences processed in parallel)
* `block_size = 32` (Maximum context length for predictions)
* `max_iters = 5000` (Number of training iterations)
* `learning_rate = 1e-3` (Optimizer step size)
* `n_embd = 64` (Embedding dimension)
* `n_head = 4` (Number of self-attention heads)
* `n_layer = 4` (Number of Transformer blocks)
* `dropout = 0.0` (Dropout rate for regularization)
