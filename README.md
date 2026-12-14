 <div align="center">

# Bhagavad Gita NLP Chatbot using Semantic Search and FAISS

**Natural Language Processing · Sentence Transformers · Vector Search · Conversational AI**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Sentence_Transformers-blue)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-00A67E)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-Transformers-yellow?logo=huggingface)
![Gradio](https://img.shields.io/badge/Gradio-Interface-orange?logo=gradio)
![Status](https://img.shields.io/badge/Status-Research_Prototype-blue)

*An NLP-powered Bhagavad Gita chatbot that combines sentence embeddings, vector indexing, and multilingual verse retrieval to help users explore the teachings of the Bhagavad Gita through natural-language interaction.*

</div>

---

## Project Overview

The Bhagavad Gita NLP Chatbot explores the application of Natural Language Processing and semantic representation techniques to make ancient philosophical knowledge more accessible through an interactive chatbot.

The project uses Sentence Transformers to generate dense vector representations of Bhagavad Gita verses and FAISS to construct an efficient similarity-search index.

The underlying dataset contains Bhagavad Gita verses, chapter and verse references, and their English, Hindi, and Sanskrit representations.

An interactive Gradio interface allows users to request specific verses and retrieve their corresponding meanings in different languages.

The project demonstrates the practical application of NLP, sentence embeddings, vector indexing, and multilingual text processing in a domain-specific knowledge retrieval system.

## Project Objectives

- Develop an interactive chatbot for exploring Bhagavad Gita verses.
- Apply Sentence Transformers to represent verse content as dense embeddings.
- Build a FAISS index for efficient vector similarity search.
- Organize verses using chapter and verse references.
- Support English, Hindi, and Sanskrit verse retrieval.
- Create an accessible chatbot interface using Gradio.
- Explore the application of semantic search in knowledge retrieval.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| NLP Framework | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| Data Processing | Pandas, NumPy |
| Interface | Gradio |
| Development Environment | Jupyter Notebook / Kaggle |
| Dataset | Bhagavad Gita CSV |

## Dataset Description

The project uses the `Bhagwad_Gita.csv` dataset containing structured Bhagavad Gita verse information.

The notebook accesses the following columns:

| Column | Description |
|---|---|
| `chapter` | Bhagavad Gita chapter number |
| `verse` | Verse number within the chapter |
| `engmeaning` | English interpretation of the verse |
| `hinmeaning` | Hindi interpretation of the verse |
| `shlok` | Sanskrit verse text |

The notebook combines chapter numbers, verse numbers, and English meanings to create a searchable text representation.

Example:

```text
Chapter 2 Verse 62:
When a person thinks about objects,
attachment develops, and from attachment,
desire arises...
```

## System Architecture

The project follows an NLP-based retrieval architecture consisting of dataset preprocessing, sentence embedding generation, vector indexing, verse retrieval, and interactive response delivery.

### Architecture Diagram

```mermaid
flowchart TD
    A[Bhagavad Gita Dataset] --> B[Data Loading and Preprocessing]
    B --> C[Verse Text Preparation]
    C --> D[Sentence Transformer]
    D --> E[Vector Embeddings]
    E --> F[FAISS Index Construction]
    G[User Query] --> H[Gradio Interface]
    H --> I[Query Processing]
    I --> J[Verse Retrieval]
    F --> J
    J --> K[Language Selection]
    K --> L[English / Hindi / Sanskrit Response]
    L --> M[User Interface]
```

<sub>Architecture illustrates the intended semantic retrieval flow. The current notebook builds the FAISS index but its chatbot response function uses direct chapter-and-verse lookup rather than querying that index.</sub>

## Methodology

### 1. Dataset Loading and Preprocessing

The Bhagavad Gita dataset is loaded using Pandas.

The preprocessing workflow:

- Load the CSV dataset.
- Normalize column names.
- Prepare verse-level text representations.
- Combine chapter and verse identifiers with English meanings.
- Organize the data for retrieval.

### 2. Sentence Transformer Model

The project uses the pretrained `all-MiniLM-L6-v2` model from Sentence Transformers.

The model converts textual representations of Bhagavad Gita verses into dense numerical embeddings.

These embeddings represent semantic information in a vector space.

### 3. Generate Sentence Embeddings

Each prepared verse is encoded into a numerical vector.

```python
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(
    df["full_text"].tolist(),
    show_progress_bar=True
)
```

These embeddings form the foundation for vector-based similarity retrieval.

### 4. FAISS Vector Indexing

FAISS is used to construct an efficient vector index.

The notebook uses `IndexFlatL2`, which performs exact nearest-neighbor search using L2 distance.

```python
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(
    np.array(embeddings).astype("float32")
)
```

This prepares the verse embeddings for similarity-based retrieval.

### 5. Verse Retrieval and Language Selection

The current notebook implements direct chapter-and-verse lookup using regular-expression-based query parsing.

Users can request a specific reference, such as:

```text
Chapter 2 shloka 1
```

The function retrieves the corresponding dataset row and returns the requested language representation.

Supported language options:

- English (`eng`)
- Hindi (`hin`)
- Sanskrit (`san`)

**Implementation note:** The current `get_gita_answer()` function does not yet execute a FAISS nearest-neighbor query. Connecting the query embeddings to `index.search()` is a required next step for fully functional natural-language semantic retrieval.

### 6. Interactive Gradio Interface

Gradio provides the interactive interface for the chatbot.

The interface includes:

- A text input for chapter and verse queries.
- A language selector.
- A response area for displaying the retrieved content.

The interface connects user input with the chatbot retrieval function.

## Example Interaction

**User Query:**

```text
Chapter 2 shloka 1
```

**Language:** Hindi

**Chatbot:** Returns the corresponding Hindi meaning from the Bhagavad Gita dataset.

The same verse can also be requested in English or Sanskrit by changing the language selection.

## Project Results

The current implementation demonstrates:

- Loading and preprocessing structured spiritual text.
- Generating sentence embeddings using a pretrained transformer.
- Constructing a FAISS vector index.
- Retrieving verses through chapter and verse references.
- Supporting English, Hindi, and Sanskrit responses.
- Creating an interactive chatbot using Gradio.

The notebook does not provide a measured retrieval-accuracy benchmark or comparative performance evaluation. These can be added after implementing and testing the complete semantic retrieval pipeline.

## Repository Structure

```text
Bhagavad-Gita-NLP-Chatbot/
│
├── Bhagwad_Gita.csv
│
├── bhagavad-gita-chatbot-using-nlp.ipynb
│
├── README.md
│
├── LICENSE
│
└── .gitignore
```

## Installation and Execution

### Prerequisites

- Python 3.10 or later.
- Jupyter Notebook or Kaggle Notebook.
- Required Python libraries.

### 1. Clone the Repository

```bash
git clone https://github.com/Rahul29999/Bhagavad-Gita-NLP-Chatbot-using-Semantic-Search-and-FAISS.git

cd Bhagavad-Gita-NLP-Chatbot-using-Semantic-Search-and-FAISS
```

### 2. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install pandas numpy sentence-transformers faiss-cpu gradio
```

### 3. Open the Notebook

```bash
jupyter notebook
```

Open the Bhagavad Gita chatbot notebook and execute its cells sequentially.

### 4. Configure the Dataset Path

The original notebook uses a Kaggle dataset path:

```python
df = pd.read_csv(
    "/kaggle/input/bhagwad-gita-dataset/Bhagwad_Gita.csv"
)
```

For local execution, if the CSV is in the repository root, change it to:

```python
df = pd.read_csv("Bhagwad_Gita.csv")
```

### 5. Launch the Chatbot

The notebook launches the Gradio interface using:

```python
gr.Interface(
    fn=chatbot_interface,
    inputs=[
        gr.Textbox(
            label="Ask your question"
        ),
        gr.Radio(
            ["eng", "hin", "san"],
            label="Select language"
        )
    ],
    outputs="text",
    title="Bhagavad Gita NLP Chatbot",
    description="Retrieve Bhagavad Gita verses in English, Hindi, or Sanskrit."
).launch()
```

## Future Enhancements

- Implement complete FAISS-based semantic query retrieval.
- Support natural-language questions without requiring chapter and verse numbers.
- Add multilingual sentence embedding support.
- Introduce Retrieval-Augmented Generation (RAG).
- Integrate an LLM for context-aware explanations grounded in retrieved verses.
- Build a Streamlit or web-based application.
- Add conversational memory for multi-turn interactions.
- Implement verse relevance scoring and retrieval evaluation.
- Add text-to-speech functionality.
- Deploy the application using Docker and cloud infrastructure.

## Skills Demonstrated

- Natural Language Processing (NLP)
- Sentence Transformers
- Semantic Embeddings
- FAISS Vector Indexing
- Information Retrieval
- Text Preprocessing
- Multilingual Text Processing
- Python Programming
- Gradio Application Development
- Machine Learning
- Knowledge Retrieval Systems

## Author

**Rahul Kumar Sharma**

---

<div align="center">

**Ancient Wisdom · Natural Language Processing · Modern AI**

</div>

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
