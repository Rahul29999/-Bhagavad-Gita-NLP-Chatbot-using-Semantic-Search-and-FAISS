<div align="center">

# Bhagavad Gita NLP Chatbot

**Semantic Verse Retrieval · Sentence Transformers · FAISS · Multilingual Responses**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-00A67E)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-Embeddings-blue)
![Gradio](https://img.shields.io/badge/Gradio-Interface-orange?logo=gradio)
![License](https://img.shields.io/badge/License-MIT-green)

*Explore Bhagavad Gita verses through natural-language search, with relevant verse references and English, Hindi, or Sanskrit content.*

</div>

---

## Overview

This project is an NLP-based Bhagavad Gita verse retrieval application. It converts the English interpretation of each verse into a dense sentence embedding using `all-MiniLM-L6-v2`, indexes the vectors with FAISS, and retrieves relevant verses for a user's natural-language query.

The application also supports direct chapter-and-verse lookup. Retrieved results include the chapter, verse number, Sanskrit shloka, transliteration, and the selected English or Hindi meaning. A Gradio interface provides a simple way to interact with the retrieval pipeline.

The original notebook created sentence embeddings and a FAISS index but its chatbot function only handled chapter/verse lookup. This production-oriented package connects query embedding to `index.search()` so semantic retrieval is part of the actual application workflow.

## Capabilities

- Natural-language semantic search over English verse meanings.
- FAISS cosine-similarity retrieval using normalized embeddings and `IndexFlatIP`.
- Direct lookup by chapter and verse, for example `Chapter 2 shloka 47`.
- English, Hindi, and Sanskrit output selection.
- Ranked results with similarity scores and verse references.
- Dataset schema validation and clear error messages.
- Reusable retrieval service separated from the UI.
- Unit tests and GitHub Actions test workflow.

## Architecture

```mermaid
flowchart TD
    A[Bhagavad Gita CSV] --> B[Schema Validation and Text Preparation]
    B --> C[Sentence Transformer: all-MiniLM-L6-v2]
    C --> D[Normalized Verse Embeddings]
    D --> E[FAISS Inner Product Index]
    F[User Query] --> G[Gradio Interface]
    G --> H{Query Type}
    H -->|Chapter and verse| I[Exact Verse Lookup]
    H -->|Natural language| J[Encode Query]
    J --> E
    E --> K[Top-k Relevant Verses]
    I --> L[Language Formatting]
    K --> L
    L --> M[Ranked Verse Results]
```

## Dataset

Place the original dataset at `data/Bhagwad_Gita.csv` or in the repository root as `Bhagwad_Gita.csv`.

The application expects these columns (case-insensitive):

| Column | Purpose |
|---|---|
| `Chapter` | Chapter number |
| `Verse` | Verse number |
| `Shloka` | Sanskrit verse text |
| `Transliteration` | Romanized Sanskrit text |
| `HinMeaning` | Hindi meaning |
| `EngMeaning` | English meaning used for semantic indexing |

`ID` and `WordMeaning` may also be present; they are not required by the retrieval pipeline. The notebook output showed these eight dataset columns. The CSV itself is not redistributed in this package; use the dataset already present in your repository or obtain it from its original source and respect its license.

## Project Structure

```text
Bhagavad-Gita-NLP-Chatbot/
├── .github/
│   └── workflows/
│       └── tests.yml
├── artifacts/
│   └── .gitkeep
├── data/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── app.py
│   └── retrieval.py
├── tests/
│   └── test_retrieval.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── LICENSE
├── README.md
└── requirements.txt
```

Keep the original exploratory notebook (`bhagavad-gita-chatbot-using-nlp (2).ipynb`, or its existing repository filename) in the repository. This package does not overwrite it.

## Quick Start

### 1. Requirements

- Python 3.10 or later
- The Bhagavad Gita CSV described above
- Internet access on first run to download the Sentence Transformers model

### 2. Create an environment

**Windows (Command Prompt):**

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add the dataset

```text
data/Bhagwad_Gita.csv
```

### 4. Launch the application

```bash
python -m src.app
```

Open the local URL printed by Gradio (normally `http://127.0.0.1:7860`). The model is downloaded and loaded on the first launch; subsequent launches can reuse the local model cache.

### 5. Run tests

```bash
pytest -q
```

## Example Queries

**Semantic query:** `How can I remain calm when facing difficulties?`

The system embeds the question, searches the FAISS index, and returns the top matching verses with their references and selected language meaning. Semantic relevance is a retrieval score, not a theological or factual correctness guarantee.

**Exact lookup:** `Chapter 2 shloka 47`

The system retrieves the specified verse directly rather than performing vector search.

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `GITA_DATA_PATH` | `data/Bhagwad_Gita.csv` (with root fallback) | Dataset path |
| `GITA_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence Transformer model |
| `GITA_TOP_K` | `5` | Default number of semantic results |
| `GITA_HOST` | `127.0.0.1` | Gradio bind address |
| `GITA_PORT` | `7860` | Gradio port |

For a public deployment, configure the host and platform networking appropriately. Do not expose private datasets or credentials.

## Retrieval Design

1. Validate required dataset columns and remove rows without usable English meanings.
2. Prepare an index text containing chapter, verse, and English meaning.
3. Encode all verse texts with `all-MiniLM-L6-v2`.
4. L2-normalize embeddings and add them to a FAISS inner-product index. For normalized vectors, inner product is equivalent to cosine similarity.
5. Encode each natural-language query with the same model and normalization.
6. Retrieve the top-k nearest verses and return their references and multilingual content.

The current implementation uses exact FAISS search (`IndexFlatIP`). It is appropriate for a small verse collection and avoids introducing approximate-index tuning without a demonstrated need.

## Evaluation and Limitations

The supplied notebook demonstrates embedding generation and FAISS index construction, but it does not contain a labelled query/verse evaluation set or measured retrieval benchmarks. Therefore, this repository does not claim a specific accuracy, precision, recall, or latency figure.

For a rigorous evaluation, create a held-out set of user questions mapped to relevant verse references and report Recall@k, MRR, and nDCG. Human review is also important because semantic similarity does not establish interpretive correctness. The system retrieves source text; it does not generate authoritative religious or personal advice.

## Future Improvements

- Build a curated question-to-verse evaluation dataset.
- Add multilingual query embeddings and language-aware retrieval.
- Add optional RAG-based explanations with citations to retrieved verse references.
- Persist embeddings and FAISS indexes to avoid rebuilding them on every deployment.
- Add API endpoints, Docker-based deployment, structured logging, and monitoring.
- Add retrieval filters by chapter and metadata.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.

## Author

**Rahul Kumar Sharma**  
B.Tech, Mining Engineering — IIT (ISM) Dhanbad  
GitHub: [Rahul29999](https://github.com/Rahul29999)  
LinkedIn: [Rahul Kumar Sharma](https://linkedin.com/in/rahul-kumar-sharma-aa0b57233)

---

<div align="center">**Ancient Wisdom · Semantic Search · Natural Language Processing**</div>
