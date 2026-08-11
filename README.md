Listed directory antigravity
Listed directory scratch

# basic-rag-pipeline

A modular, learning-focused **Retrieval-Augmented Generation (RAG)** pipeline built from scratch using Python.

This repository demonstrates the step-by-step mechanics of a basic RAG system—from raw text ingestion and semantic chunking to vector indexing, similarity retrieval, prompt grounding, and LLM inference. Rather than hiding core logic behind high-level framework abstractions, every stage of the pipeline is explicitly implemented across clean, single-purpose Python scripts.

---

## 📌 Table of Contents

- [What is RAG & Why Use It?](#-what-is-rag--why-use-it)
- [System Architecture](#-system-architecture)
- [Pipeline Breakdown](#-pipeline-breakdown)
- [File Architecture & Responsibilities](#-file-architecture--responsibilities)
- [Technical Deep Dive](#-technical-deep-dive)
  - [Embedding Model](#embedding-model-sentence-transformersall-minilm-l6-v2)
  - [Vector Indexing with FAISS](#vector-indexing-with-faiss)
  - [Top-K Similarity Retrieval](#top-k-similarity-retrieval)
  - [Prompt Grounding & LLM Generation](#prompt-grounding--llm-generation)
  - [OpenRouter Integration](#openrouter-integration--openai-compatible-client)
- [Technologies Used](#-technologies-used)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation & Virtual Environment](#installation--virtual-environment)
  - [Environment Configuration](#environment-configuration)
- [Running the Pipeline](#-running-the-pipeline)
- [Examples & Expected Behavior](#-examples--expected-behavior)
  - [In-Domain Query](#1-in-domain-query)
  - [Out-of-Domain Query](#2-out-of-domain-query)
- [Current Limitations](#-current-limitations)
- [Future Improvements](#-future-improvements)
- [What I Learned](#-what-i-learned)
- [Security Notes](#-security-notes)
- [Conclusion](#-conclusion)

---

## 💡 What is RAG & Why Use It?

**Retrieval-Augmented Generation (RAG)** is an AI framework that enhances Large Language Model (LLM) responses by connecting them to external, verifiable knowledge sources.

### The Problem with Standard LLMs
Standard LLMs generate responses based purely on their pre-trained **parametric memory**. This introduces three main challenges:
1. **Hallucinations**: Models may confidently produce false or fabricated statements when missing specific facts.
2. **Outdated Knowledge**: Model knowledge is frozen at its training cutoff date.
3. **Lack of Proprietary Context**: LLMs have no visibility into private documents, enterprise data, or domain-specific knowledge bases unless fine-tuned or provided context at query time.

### The RAG Solution
RAG separates **knowledge retrieval** from **text generation**:
- When a user asks a question, the system searches an external dataset (**non-parametric memory**) for relevant context passages.
- The retrieved context passages are dynamically injected into the LLM's prompt.
- The LLM synthesizes an answer using **ONLY** the provided context, constraining hallucinations and grounding the output in source facts.

---

## 🏗️ System Architecture

```text
  [ KB.txt ] (Raw Knowledge Base)
      │
      ▼
 [ chunks.py ] ──► [ chunks.json ] (Text Chunks)
      │
      ▼
  [ embed.py ] ──► [ FAISS Index ] (Dense Vector Store)
      │
      ▼
[ retrieve.py ] ◄── User Query ("Where are Aurora Peak tents manufactured?")
      │
      ▼ (Top-K Context)
  [ test.py ]   ──► Formatted Grounded Prompt
      │
      ▼
[ OpenRouter API ] (OpenAI SDK Client)
      │
      ▼
 [ GPT-OSS-20B ]
      │
      ▼
 [ Final Answer ] ("Aurora Peak tents are manufactured in Porto, Portugal.")
```

---

## 🔄 Pipeline Breakdown

The project executes a linear 7-stage processing pipeline:

| Stage | Step | Description |
| :--- | :--- | :--- |
| **1** | **Knowledge Base** | Ingests unstructured source text from `KB.txt`. |
| **2** | **Text Chunking** | Splits large text into smaller overlapping passages (`chunks.py`) and outputs `chunks.json`. |
| **3** | **Embedding Generation** | Converts raw text chunks into 384-dimensional dense vectors using `sentence-transformers/all-MiniLM-L6-v2`. |
| **4** | **FAISS Vector Indexing** | Stores generated embeddings in a local FAISS L2 vector index for rapid spatial similarity lookups. |
| **5** | **Similarity Retrieval** | Embeds user queries into vector space and retrieves top-$k$ nearest chunk vectors using Euclidean distance. |
| **6** | **Prompt Construction** | Combines retrieved context passages, user query, and strict grounding instructions into a clean prompt. |
| **7** | **LLM Generation** | Passes the grounded prompt to `GPT-OSS-20B` via OpenRouter to produce the final answer. |

---

## 📁 File Architecture & Responsibilities

The codebase is split into lightweight Python modules, each with a single responsibility:

* **`chunks.py`**
  - Ingests raw document text from `KB.txt`.
  - Uses `RecursiveCharacterTextSplitter` from LangChain to divide text into manageable passages (e.g., chunk size with small overlap to preserve boundary context).
  - Serializes structured chunk passages to `chunks.json`.

* **`embed.py`**
  - Reads text chunks from `chunks.json`.
  - Instantiates the `sentence-transformers/all-MiniLM-L6-v2` model.
  - Generates vector embeddings for every passage.
  - Builds an in-memory FAISS L2 index (`faiss.IndexFlatL2`) and saves the index and chunk metadata to disk.

* **`retrieve.py`**
  - Loads the persisted FAISS vector index and corresponding chunk mapping.
  - Accepts a natural language query string.
  - Embeds the query and queries FAISS to return the top-$k$ most similar context passages.

* **`test.py`**
  - Main application entry point for running RAG inference.
  - Accepts user questions, calls `retrieve.py` for relevant passages, constructs the grounded prompt, sends the request to OpenRouter via the OpenAI SDK, and prints the output.

---

## 🔬 Technical Deep Dive

### Embedding Model: `sentence-transformers/all-MiniLM-L6-v2`
This pipeline uses `sentence-transformers/all-MiniLM-L6-v2` to map text into numerical representations:
- **Architecture**: A compact 6-layer MiniLM transformer model optimized for sentence embeddings.
- **Dimensionality**: Produces **384-dimensional** dense vector representations.
- **Rationale**: Delivers high semantic retrieval quality while remaining lightweight, fast on CPU execution, and resource-friendly for local experimentation.

### Vector Indexing with FAISS
**FAISS** (Facebook AI Similarity Search) is an open-source library built specifically for efficient dense vector similarity search:
- **Indexing Engine**: Uses `faiss.IndexFlatL2`, performing exact Euclidean ($L_2$) distance calculations between vectors.
- **Rationale**: Eliminates the overhead of managing a complex vector database server while providing sub-millisecond similarity lookups over high-dimensional vectors.

### Top-K Similarity Retrieval
During retrieval:
1. The user's search query $q$ is embedded into a 384-dimensional vector $\mathbf{v}_q$.
2. FAISS calculates the vector distance $d(\mathbf{v}_q, \mathbf{v}_c) = \|\mathbf{v}_q - \mathbf{v}_c\|_2$ against all indexed passage vectors $\mathbf{v}_c$.
3. The $k$ passages with the shortest spatial distance (highest similarity) are selected as context.

### Prompt Grounding & LLM Generation
To prevent hallucination, retrieved context passages are supplied directly into the system prompt with strict grounding instructions:

```text
Answer the question using ONLY the context below. If the answer isn't in the context, say you don't know.

Context:
---
[Retrieved Chunk 1]
[Retrieved Chunk 2]
---

Question: [User Query]
```

### OpenRouter Integration & OpenAI-Compatible Client
The project calls **GPT-OSS-20B** hosted on OpenRouter. OpenRouter provides an OpenAI-compatible REST endpoint, allowing the application to use the standard `openai` Python SDK by overriding the `base_url`:

```python
from openai import OpenAI
import os

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)
```

---

## 🛠️ Technologies Used

| Category | Technology | Usage in Project |
| :--- | :--- | :--- |
| **Language** | Python | Core programming language |
| **Text Chunking** | LangChain Text Splitters | Document splitting (`RecursiveCharacterTextSplitter`) |
| **Embeddings** | Hugging Face `sentence-transformers` | 384-dimensional vector generation (`all-MiniLM-L6-v2`) |
| **Vector Store** | FAISS (`faiss-cpu`) | Vector indexing and $L_2$ distance search |
| **LLM Gateway** | OpenRouter API | API gateway routing requests to `GPT-OSS-20B` |
| **LLM SDK** | OpenAI Python SDK | Standardized client configured with OpenRouter `base_url` |
| **Configuration** | `python-dotenv` | Environment variable management for API keys |

---

## 📂 Project Structure

```text
basic-rag-pipeline/
│
├── KB.txt               # Raw text knowledge base source
├── chunks.py            # Script to load KB.txt and output text chunks
├── chunks.json          # Generated text chunk passages
├── embed.py             # Script to build embeddings and save FAISS index
├── faiss_index/         # Directory holding serialized FAISS vector index & metadata
│   ├── index.faiss
│   └── index.pkl
├── retrieve.py          # Vector retrieval logic (Top-K similarity search)
├── test.py              # Main execution script (Prompt building + OpenRouter LLM call)
├── .env                 # Local environment variables (API keys - gitignored)
├── .env.example         # Example template for environment configuration
├── .gitignore           # Version control ignore rules
└── requirements.txt     # Python project dependencies
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10 or higher installed.
- An active [OpenRouter API key](https://openrouter.ai/).

### Installation & Virtual Environment

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/basic-rag-pipeline.git
   cd basic-rag-pipeline
   ```

2. **Create a virtual environment:**
   - **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Environment Configuration

1. Create a `.env` file in the root directory:
   ```bash
   touch .env
   ```
2. Add your OpenRouter API key:
   ```env
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   ```

---

## ⚡ Running the Pipeline

Before running queries, process the knowledge base and construct the vector index by running the scripts in sequential order.

### Step 1: Split Knowledge Base into Chunks
Reads `KB.txt` and outputs `chunks.json`:
```bash
python chunks.py
```

### Step 2: Generate Embeddings and Vector Index
Processes `chunks.json` through `all-MiniLM-L6-v2` and saves the index to disk:
```bash
python embed.py
```

### Step 3: Execute RAG Query Inference
Run the main RAG application to perform similarity search and generate a grounded answer:
```bash
python test.py
```

---

## 🧪 Examples & Expected Behavior

### 1. In-Domain Query

**User Question:**
> *"Where are Aurora Peak tents manufactured?"*

**System Behavior:**
- **Retrieval:** `retrieve.py` identifies relevant passages in `KB.txt` discussing tent manufacturing locations.
- **Generation Output:**
  ```text
  Aurora Peak tents are manufactured in Porto, Portugal.
  ```

---

### 2. Out-of-Domain Query

**User Question:**
> *"What is the capital of Pakistan?"*

**System Behavior:**
- **Retrieval:** `retrieve.py` finds no relevant facts about Pakistan in `KB.txt`.
- **Generation Output:**
  ```text
  I don't know.
  ```
- **Explanation:** The prompt's strict grounding instruction ("*If the answer isn't in the context, say you don't know*") prevents the LLM from falling back on its parametric memory to answer "Islamabad". Because the answer is absent from the knowledge base, it declines to answer.

---

## ⚠️ Current Limitations

This educational implementation highlights core principles, but has several design constraints:

- **Basic Dense Retrieval Only**: Relies exclusively on vector distance search without lexical (keyword) matching.
- **Sub-optimal Retrieval Ranking**: Raw vector similarity search without reranking can occasionally surface adjacent or noisy chunks higher than ideal.
- **Fixed Chunk Size**: Fixed character boundary splitting can split coherent sentences or combine unrelated statements.
- **No Reranking**: Context passages are passed directly to the LLM without a second-pass cross-encoder reranker.
- **No Hybrid Search**: Lacks BM25 sparse keyword integration, which can impair retrieval for exact terms like model numbers or proper nouns.
- **No Metadata Filtering**: Chunks do not track source attributes (e.g., date, category, author) to support filtered vector queries.
- **No Evaluation Framework**: Does not include automated benchmarking tools (e.g., RAGAS or TruLens) to quantify context recall and answer faithfulness.

---

## 🔮 Future Improvements

- [ ] **Upgraded Embedding Models**: Upgrade from `all-MiniLM-L6-v2` to higher-dimensional models (e.g., `bge-large-en-v1.5` or `nomic-embed-text`).
- [ ] **Semantic Chunking**: Implement document header or semantic similarity-based splitting rather than fixed character lengths.
- [ ] **Hybrid Retrieval (BM25 + Vector)**: Combine sparse BM25 keyword search with FAISS dense vectors via Reciprocal Rank Fusion (RRF).
- [ ] **Cross-Encoder Reranking**: Insert a reranking model (such as `bge-reranker-large`) to re-order top-$k$ retrieved chunks before LLM prompting.
- [ ] **Similarity Thresholding**: Filter out retrieved passages whose vector similarity falls below a minimum confidence threshold.
- [ ] **Conversation Memory**: Support multi-turn chat history for follow-up questions.
- [ ] **Streaming Responses**: Implement response streaming via OpenAI SDK streams for real-time output rendering.
- [ ] **Automated RAG Evaluation**: Integrate frameworks like RAGAS to measure context precision, recall, and answer grounding.
- [ ] **Alternative LLM Providers**: Add configuration options to swap OpenRouter with **Groq** for high-speed inference.

---

## 🎓 What I Learned

Building this RAG pipeline step-by-step provided essential insights into core AI engineering principles:

1. **Vector Embeddings**: How sentence transformers map unstructured text into dense vector spaces where spatial closeness reflects semantic meaning.
2. **Vector Search Indexing**: How index structures like FAISS perform rapid $L_2$ nearest-neighbor lookups over high-dimensional spaces.
3. **Prompt Grounding**: How explicit system instructions restrict model output to external context and eliminate hallucinations.
4. **Pipeline Modularization**: The value of separating document preparation, embedding generation, vector retrieval, and LLM inference into clean, testable stages.

---

## 🔒 Security Notes

- **Protect API Keys**: API keys (such as `OPENROUTER_API_KEY`) must never be hardcoded into Python scripts or committed to GitHub repositories.
- **Environment Isolation**: Always store secrets in a `.env` file and ensure `.env` is listed in `.gitignore`:
  ```text
  # .gitignore snippet
  .env
  venv/
  chunks.json
  faiss_index/
  __pycache__/
  ```

---

## 📜 Conclusion

The `basic-rag-pipeline` repository demonstrates the complete inner workings of Retrieval-Augmented Generation in Python. By implementing chunking, vector indexing, retrieval, and prompt grounding explicitly, this project provides a clear foundation for understanding how modern LLM applications combine external data with generative models.
