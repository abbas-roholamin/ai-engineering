# 🔎 Embedding Semantic Search

**Sentence Embeddings · Semantic Search · Cosine Similarity · Sentence Transformers**

A small AI engineering project that finds the sentence most similar in meaning to a user's query. We implemented semantic search twice — once with the built-in `sentence-transformers` utility and once by manually comparing cosine similarity — so the two approaches can be compared side by side.

---

## What We Implemented

### 1. `buildin_semantic_search.py` — search with the built-in utility

- Loaded the pretrained `sentence-transformers/all-MiniLM-L6-v2` model.
- Defined a small corpus of four sentences about people and weather.
- Encoded both the corpus and the user's query into sentence embeddings.
- Called `util.semantic_search(query_embeddings, sentences_embeddings, top_k=1)` to rank the corpus by similarity.
- Used the returned `corpus_id` to print the closest sentence.

```python
sentences_embeddings = model.encode(sentences)
query_embeddings = model.encode(user_input)

result = util.semantic_search(query_embeddings, sentences_embeddings, top_k=1)
print(sentences[result[0][0]["corpus_id"]])
```

### 2. `custom_semantic_search.py` — manual cosine similarity search

- Reused the same model and corpus.
- Encoded the corpus and query the same way.
- Wrote a `find_closest()` function that loops over every sentence embedding.
- Computed similarity with `util.cos_sim(vector, query_embeddings).item()`.
- Kept the index with the highest score and returned the matching sentence.

```python
for index, vector in enumerate(sentences_embeddings):
    similarity = util.cos_sim(vector, query_embeddings).item()

    if similarity > closest_score:
        closest_index = index
        closest_score = similarity

return sentences[closest_index]
```

### Shared design

- Both scripts use the same model, corpus, and command-line interface.
- `dotenv.load_dotenv()` loads environment variables from `.env`.
- No training or fine-tuning — we only run inference with a pretrained embedding model.
- `top_k=1` in the built-in version and the single best match in the custom version return the same result.

---

## Topics Covered

| Topic | What we covered |
| --- | --- |
| **Embeddings** | Turning text into dense numeric vectors that represent meaning rather than exact words. |
| **Semantic Search** | Retrieving the item whose meaning is closest to the query, even when the wording differs. |
| **Sentence Transformers** | Using the `SentenceTransformer` class to encode sentences with one model call. |
| **all-MiniLM-L6-v2** | A compact 384-dimensional sentence embedding model that is fast enough to run locally. |
| **Cosine Similarity** | Measuring the angle between two vectors; a score near `1` means the meanings are close. |
| **Top-k Retrieval** | Ranking a corpus by score and selecting the best match (or the best `k` matches). |
| **Built-in vs. Custom Search** | Comparing `util.semantic_search()` with a manual loop over vectors. |
| **Environment Configuration** | Loading a Hugging Face token from `.env` with `python-dotenv`. |

---

## How It Works

### From text to vectors

The model converts each sentence into a fixed-size vector of 384 numbers. Sentences with similar meanings end up close together in this vector space, even if they do not share the same words.

For example, the query *"The weather is beautiful"* is close to *"Today is a sunny day"* because the model has learned that weather and sunny days are related.

### Ranking by cosine similarity

Cosine similarity compares two vectors by measuring the angle between them:

- `1` — same direction, very similar meaning
- `0` — unrelated
- `-1` — opposite direction

The built-in utility computes this for every corpus sentence and returns the results sorted from highest to lowest score. The custom version performs the same calculation manually, one sentence at a time.

### Built-in search vs. manual search

| | `buildin_semantic_search.py` | `custom_semantic_search.py` |
| --- | --- | --- |
| Similarity calculation | Handled by `util.semantic_search` | Explicit loop with `util.cos_sim` |
| Result format | Nested list of matches and scores | Single best sentence |
| Best for | Quick retrieval and top-k results | Understanding how ranking works internally |

---

## Project Structure

```text
embedding/
├── buildin_semantic_search.py   # Search using util.semantic_search
├── custom_semantic_search.py    # Search with a manual cosine-similarity loop
├── .env                         # Local token (not committed)
├── .env.example                 # Environment variable template
├── .gitignore                   # Excludes .env from version control
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Internet access for the first model download (the model is cached locally afterward)
- A Hugging Face token is optional for this public model

### 1. Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the dependencies

```powershell
py -m pip install sentence-transformers python-dotenv
```

Tested with `sentence-transformers 6.3.0`, `transformers 5.25.1`, `torch 2.15.0`, and `python-dotenv 1.2.4`.

### 3. Configure `.env`

The model is public, so no token is required. If you want to authenticate requests or avoid anonymous rate limits, add a Hugging Face token:

```dotenv
HF_TOKEN=your_hugging_face_token
```

The token is picked up from the environment by the Hugging Face libraries.

### 4. Run a search

```powershell
py buildin_semantic_search.py
```

```text
Share you filling: The weather is beautiful
Today is a sunny day
```

```powershell
py custom_semantic_search.py
```

```text
Share you filling: The weather is beautiful
Today is a sunny day
```

The first run downloads the `all-MiniLM-L6-v2` checkpoint (about 90 MB) into the Hugging Face cache. After that, both scripts run locally.

---

## Notes and Limitations

- The corpus is hard-coded and tiny; this is a demonstration, not a production search index.
- Embeddings are recomputed on every run. A real application would cache or persist them in a vector database.
- The model was trained mainly on English text and has a limited input length, so very long or non-English queries may be truncated or less accurate.
- Semantic search ranks existing sentences; it does not generate new answers.
- The prompt currently reads `Share you filling:` in both scripts. Change it to `Share your feeling:` if you want cleaner CLI output.

---

## References

- [Sentence Transformers documentation](https://www.sbert.net/)
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Semantic search with Sentence Transformers](https://www.sbert.net/examples/applications/semantic-search/README.html)
- [Cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity)
