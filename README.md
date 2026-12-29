# Local-Rag-Agent

I made this project to learn more about Generative AI and build a Retrieval-Augmented Generation (RAG) system from the ground up.

It lets you add your own documents to a local database, then chat with a language model that uses relevant passages from those documents to answer your questions. The chat model and retrieval models run locally; model files are downloaded the first time they are needed.

## What it does

- Ingests documents through a Gradio interface.
- Splits document text into overlapping chunks and stores them locally.
- Finds relevant chunks using both semantic (vector) search and keyword (BM25) search.
- Combines the search results and reranks them before passing the best matches to the language model.
- Keeps recent chat history and rewrites follow-up questions so they can be searched on their own.
- Includes a FiQA benchmark script to compare retrieval quality.

## How it works

```mermaid
flowchart LR
    files[Documents] --> ingest[Load and split]
    ingest --> vector[(Chroma vector store)]
    ingest --> keywords[(SQLite BM25 store)]

    question[Question and chat history] --> standalone[Rewrite follow-up question]
    standalone --> vectorSearch[Vector search]
    standalone --> keywordSearch[BM25 search]
    vectorSearch --> fusion[Reciprocal Rank Fusion]
    keywordSearch --> fusion
    fusion --> rerank[Cross-encoder reranking]
    rerank --> answer[Local Qwen or remote Gemini]
    history[Recent chat history] --> answer
    answer --> response[Answer]
```

Documents are split into 500-character chunks with a 50-character overlap. The app searches both indexes, combines their rankings with Reciprocal Rank Fusion, then uses a cross-encoder to select the most relevant passages for the answer.

## Technologies used

- **Python** for the application and retrieval pipeline.
- **Gradio** for the chat and document-ingestion interface.
- **LangChain** for document loading, text splitting, prompts, and retrieval components.
- **Chroma** and **BAAI/bge-m3** for local vector search.
- **BM25s** and **SQLite** for keyword search.
- **Qwen2.5-1.5B-Instruct** for local answer generation.
- **Google Gemini** as an optional remote answer model.
- **Ettin reranker** for reranking retrieved passages.

## How to run

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, activate it with `.venv\Scripts\activate`.

2. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Start the app from the project root. The local Qwen model is used by default:

   ```bash
   python user_interface/chat.py
   ```

   To use remote Gemini, replace the placeholder in `models/.env` with your Google
   API key, then start the app with:

   ```bash
   python user_interface/chat.py remote
   ```

   Open the local URL printed by Gradio. Use the **Document Database** tab to select and ingest documents, then ask questions in the **Chat** tab.

The first local run downloads the language, embedding, and reranking models. The app stores its runtime database under `user_interface/runtime/data`.

## Retrieval evaluation

The included test script evaluates BM25, vector, and hybrid retrieval against the FiQA benchmark, using NDCG@10 over a sample of 50 queries:

```bash
python -m test.run_test
```

If the FiQA dataset is not present yet, the script downloads it before running the evaluation.
