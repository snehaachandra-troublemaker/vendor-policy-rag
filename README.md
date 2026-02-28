# 🏢 Vendor Policy RAG System

A **Retrieval-Augmented Generation (RAG)** system that answers vendor queries by searching through company policy documents using semantic search and LLM-powered responses.

## 🏗️ Architecture

```
User Question
      │
      ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Document    │────▶│ FAISS Vector │────▶│  Groq LLM   │
│  Processor   │     │    Store     │     │ (Llama 3.3) │
└─────────────┘     └──────────────┘     └─────────────┘
  Load → Chunk        Semantic Search      Generate Answer
  → Embed                                  + Citations
```

### How It Works
1. **Document Processing** — Policy files are loaded, split into overlapping word-based chunks, and converted into 384-dimensional vectors using `all-MiniLM-L6-v2`
2. **Vector Storage** — Embeddings are indexed in a FAISS `IndexFlatL2` for fast similarity search
3. **Query Pipeline** — User questions are embedded, matched against the index, and the top-k chunks are used as context for the LLM to generate cited answers

## 📁 Project Structure

```
vendor-policy-rag/
├── api/
│   ├── document_processor.py   # Load, chunk, and embed policy docs
│   ├── vector_store.py         # FAISS index management + search
│   └── rag_engine.py           # RAG pipeline (retrieve + generate)
├── data/
│   └── policies/               # Policy documents (.txt)
│       ├── p2p_policy.txt
│       ├── o2c_policy.txt
│       └── cash_flow_policy.txt
├── embeddings/                 # Generated FAISS index (gitignored)
├── .env                        # API keys (gitignored)
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Conda
- A free [Groq API key](https://console.groq.com/keys)

### Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/vendor-policy-rag.git
cd vendor-policy-rag

# Create and activate conda environment
conda create -y -n vendor-policy-rag python=3.10
conda activate vendor-policy-rag

# Install dependencies
conda install -y -c conda-forge faiss-cpu sentence-transformers openai python-dotenv numpy
```

### Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### Running

```bash
cd api

# Step 1: Build the vector store (first time only)
python vector_store.py

# Step 2: Run the RAG engine
python rag_engine.py
```

## 🧪 Example Output

```
============================================================
QUESTION: What happens if an invoice is past due?
============================================================

ANSWER:
Day 31-45: A reminder email is sent to the customer billing contact
regarding the overdue balance.
Day 46-60: The collections team directly contacts the customer to
resolve potential payment delays...

CONFIDENCE: 0.76

CITATIONS:
  - O2C | Contact | 0.542
  - P2P | Contact | 0.527
  - O2C | General | 0.507
```

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Embeddings | `all-MiniLM-L6-v2` | 384-dim sentence embeddings |
| Vector DB | FAISS (`IndexFlatL2`) | Fast similarity search |
| LLM | Groq (`llama-3.3-70b-versatile`) | Free, fast answer generation |
| Framework | Python | Core language |

## 📄 License

This project is for educational and demonstration purposes.
