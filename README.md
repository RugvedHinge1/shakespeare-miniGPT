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

## 🎭 Shakespeare RAG System (Retrieval-Augmented Generation)

In addition to the from-scratch character-level language model, this repository now features an advanced, industry-grade **Retrieval-Augmented Generation (RAG) chatbot** specifically designed to answer queries about Shakespeare's works with high fidelity and zero hallucinations.

The system is implemented in `Shakespeare RAG system.ipynb` and utilizes a state-of-the-art multi-tier pipeline to guarantee safety, speed, and accuracy.

### 📐 System Architecture & 11-Step Pipeline

The chatbot executes a comprehensive **11-step pipeline** for every user query:
1. **Input Validation**: Rejects empty queries or inputs exceeding 2000 characters.
2. **Redis Cache Lookup**: Checks Upstash Redis to see if the query has been answered recently.
3. **Pinecone Semantic Retrieval**: Embeds the query and fetches the top 5 most relevant passages from the `shakespeare` index on Pinecone.
4. **LLM Response Generation**: Sends the question and retrieved passages to `Llama 3.3 70B` via the Groq API.
5. **NLI Verification**: Checks the generated response against the source passages using a DeBERTa NLI cross-encoder.
6. **Strict Retry (Anti-Hallucination)**: If NLI detects a potential contradiction (contradiction score >= 0.6), the query is retried under a strict prompt instruction ("answer using ONLY provided passages").
7. **PII Scan**: Automatically redacts emails, phone numbers, and credit cards from the response.
8. **Character Redaction**: Redacts user-specified character names using preferences fetched from Supabase.
9. **Supabase Logging**: Persistently logs the conversation turn to PostgreSQL on Supabase.
10. **Redis Caching**: Caches successful answers in Upstash Redis with a 30-minute TTL (Time-To-Live).
11. **Response Delivery**: Returns the final verified and polished response along with confidence stats.

---

### 🛠️ Technology Stack & Core Components

| Component | Technology | Role in System |
| :--- | :--- | :--- |
| **Vector Database** | **Pinecone** | Stores dense vector embeddings of Shakespeare plays and performs fast cosine similarity searches. |
| **Embedding Model** | **Hugging Face `all-MiniLM-L6-v2`** | Encodes search queries into 384-dimensional dense vectors. |
| **Inference LLM** | **Groq (`llama-3.3-70b-versatile`)** | High-speed, high-quality response generation with custom Shakespearean domain prompts. |
| **NLI Guardrails** | **Hugging Face DeBERTa (`nli-deberta-v3-small`)** | Analyzes the semantic alignment between context and response to eliminate hallucinations. |
| **Caching Layer** | **Upstash Redis** | Provides microsecond response times for cached queries to reduce API usage and latency. |
| **Data Persistence** | **Supabase (PostgreSQL)** | Maintains session-based conversation logs and stores character redaction preferences. |
| **Chat Interface** | **IPython ipywidgets** | A clean, interactive HTML-based chat interface embedded directly inside the Jupyter Notebook. |

---

## 🛠️ Project Structure

* `shakespeare miniGPT.ipynb`: The main interactive Jupyter notebook that walks through the step-by-step development of the GPT model, starting from a simple Bigram baseline model and scaling up to the final deep Transformer decoder.
* `Shakespeare RAG system.ipynb`: Interactive RAG chatbot using Pinecone, Groq, DeBERTa NLI guardrails, Supabase PostgreSQL, and Upstash Redis.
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
