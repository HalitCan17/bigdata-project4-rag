# RAG-AI Platform with Vector DB

A fully local **Retrieval-Augmented Generation (RAG)** platform that answers natural-language questions about PDF documents. It runs completely on your own machine, with no cloud APIs: PDFs are converted, chunked, embedded and stored in a vector database, and a local LLM answers using only the retrieved passages, with sources.

Developed for **SWE 307 Big Data – Project 4** at Sakarya University, using the *SAÜ Ön Lisans ve Lisans Eğitim-Öğretim ve Sınav Yönetmeliği* as the knowledge source.

## Why RAG?

LLMs don't know your private or domain-specific documents, and when asked they often make things up. Asked about the **DC** letter grade without RAG, Llama 3.2 answered *"0–4 points, coefficient 0.25"*. With RAG it answers correctly (*58.00–64.99, coefficient 1.50*) and cites the grading table it used.

## Architecture

```
                ┌──────────── Indexing (once per PDF) ────────────┐
PDF files ──► Docling ──► Markdown ──► LangChain ──► Qwen3 Embedding ──► ChromaDB
              (conversion)             (chunking)     (vectorization)    (vector store)

                ┌──────────── Query (every question) ─────────────┐
Question ──► Qwen3 Embedding ──► ChromaDB similarity search + keyword match
                                        │ top 5 chunks
                                        ▼
                              Llama 3.2 (Ollama) ──► Answer + sources
```

## Tech Stack

| Component | Tool | Role |
|---|---|---|
| Conversion | [Docling](https://github.com/docling-project/docling) (IBM) | PDF → Markdown, keeps headings and tables |
| Chunking | [LangChain](https://www.langchain.com/) | Header-aware splitting, 1000 chars / 150 overlap; tables kept intact |
| Embedding | `qwen3-embedding:0.6b` | Text → 1024-dim vectors |
| Vector DB | [ChromaDB](https://www.trychroma.com/) | Persistent local vector store (`db/`) |
| LLM server | [Ollama](https://ollama.com/) | Runs models locally |
| LLM | `llama3.2:3b` | Generates the answer from retrieved chunks |

## Features

- **Fully local and private:** no data leaves the machine.
- **Works with any PDF:** pass a file or a folder; not tied to one document.
- **Table-aware chunking:** table rows are never split, and column headers are repeated in every table chunk.
- **Hybrid retrieval:** vector similarity search plus keyword matching (Turkish-character normalized) for better recall.
- **Caching:** PDFs are hashed, so Docling conversion and embeddings run only once per document.
- **Sources:** every answer lists the PDF sections that were retrieved.
- **Debug mode:** `--ayrinti` prints the exact chunks sent to the LLM.

## Installation

Tested on Ubuntu 24.04 (WSL2) with Python 3.12.

**1. Install Ollama and pull the models**
```bash
sudo apt install zstd
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

**2. Create a virtual environment and install dependencies**
```bash
git clone https://github.com/HalitCan17/bigdata-project4-rag.git
cd bigdata-project4-rag
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Usage

```bash
# Use all PDFs in the project folder
python main.py

# Show the chunks sent to the LLM
python main.py --ayrinti

# Use a specific PDF or folder
python main.py path/to/file.pdf
python main.py path/to/pdf-folder/
```

The first run converts the PDF and builds the index. Later runs start in seconds. Type `çık` or `exit` to quit.

### Example

```
Soru > SAÜ yönetmeliğine göre DC harf notunun puan aralığı ve katsayısı nedir?

Cevap
DC harf notunun puan aralığı 58,00 - 64,99'dir. DC harf notunun katsayısı 1.50'dir.

Kaynakça (incelenen bölümler)
- EğitimÖğretimYönetmeliği.pdf — Ders başarı notu
- EğitimÖğretimYönetmeliği.pdf — Not ortalamaları
```

## Project Structure

```
├── main.py                        # RAG pipeline (conversion, chunking, indexing, retrieval, answering)
├── requirements.txt
├── EğitimÖğretimYönetmeliği.pdf   # Source document
├── EğitimÖğretimYönetmeliği.md    # Docling output (for reference)
└── db/                            # ChromaDB + Markdown cache (created at runtime, git-ignored)
```

## Limitations

- Small models (0.6B embedding, 3B LLM) keep things fast on CPU but can miss the right passage or misread it. Larger models (e.g. `qwen3-embedding:4b`) improve accuracy.
- Long articles split across chunks may not be fully retrieved. Article-level chunking is a planned improvement.

## Acknowledgements

The agent/middleware structure is adapted from freeCodeCamp's [Build a Private RAG Q&A AI Agent for Your Documents using LangChain](https://www.freecodecamp.org/news/build-a-private-rag-qa-ai-agent-for-your-documents-using-langchain/).
