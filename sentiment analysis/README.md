# 🪐 Classifier

**Sentiment Analysis · Prompt Engineering · NLI · BERT · Transformers Pipelines**

A hands-on AI engineering project that classifies text as **positive**, **negative**, or **neutral**. We solved the same task twice to compare two different ways of working with modern NLP models:

1. **Few-shot prompting an LLM** through Groq's OpenAI-compatible API.
2. **Zero-shot classification** with a pretrained DistilBERT model using the Hugging Face `pipeline`.

Both versions expose the same `Analyzer` class and a small command-line interface, which makes them easy to compare.

---

## What We Implemented

### 1. `LLM.py` — LLM-based sentiment analysis with few-shot prompting

- Created an `Analyzer` class that connects to Groq using the OpenAI Python SDK.
- Loaded the base URL, API key, model name, and generation settings from environment variables.
- Built a prompt with:
  - a **system instruction** that defines the task and output format,
  - **few-shot examples** showing positive and negative classifications,
  - the user's new text appended at the end.
- Sent the prompt through `chat.completions.create()` and returned the model's answer.
- Added a CLI that asks for a comment and prints the predicted sentiment.

Example prompt structure used in the code:

| Role      | Content                                                              |
| --------- | -------------------------------------------------------------------- |
| system    | Classify the sentiment of the text as positive, negative, or neutral |
| user      | I love the movie                                                     |
| assistant | sentiment: positive                                                  |
| user      | Game was so bad                                                      |
| assistant | sentiment: negative                                                  |
| user      | _(new input)_                                                        |

### 2. `NLI.py` — Zero-shot sentiment analysis with an NLI model

- Loaded a pretrained model through the Transformers pipeline API:
  ```python
  pipeline(
      "zero-shot-classification",
      model="typeform/distilbert-base-uncased-mnli",
  )
  ```
- Defined the candidate labels `positive`, `negative`, and `neutral`.
- Passed each user comment to the pipeline, which returns the labels ranked by confidence along with their scores.
- Reused the same `Analyzer.analyze()` and CLI structure as the LLM version.

### Shared design

- Same public method: `analyze(text) -> prediction`.
- Same entry point: `main()`.
- Configuration lives in `.env`, so model and sampling settings can change without editing code.
- No fine-tuning or training data — both approaches rely on pretrained models plus prompting.

---

## Topics Covered

| Topic                                | What we covered                                                                                                                                                                                                                                                 |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 🪐 **Classifier**                    | The opening project in the learning path. This folder starts the text-classification stage that follows it.                                                                                                                                                     |
| **Sentiment Analysis**               | Framing opinion text as a 3-way classification task and comparing an LLM approach with a dedicated NLP model.                                                                                                                                                   |
| **Prompt Engineering**               | Writing a system instruction, supplying few-shot examples, enforcing an output format, and controlling generation with temperature, token limits, `top_p`, and stop sequences.                                                                                  |
| **Natural Language Inference (NLI)** | How a model decides whether a hypothesis is entailed by, contradicts, or is neutral toward a premise, and how that mechanism enables zero-shot classification.                                                                                                  |
| **BERT Model**                       | The bidirectional Transformer encoder behind BERT, the `[CLS]`/`[SEP]` input format, and why a language model pretrained on large corpora transfers well to downstream classification. We use DistilBERT, a smaller distilled BERT variant, fine-tuned on MNLI. |
| **Using Pipeline to Run a Model**    | Loading a tokenizer, model, and post-processing steps in one call, then running inference without writing the model forward pass manually.                                                                                                                      |

---

## How It Works

### Few-shot prompting

Instead of training a classifier, we describe the task and show a couple of labeled examples. The model generalizes from those examples and continues the pattern with `sentiment: positive`, `sentiment: negative`, or `sentiment: neutral`.

Generation is configured through `.env`:

| Variable                 | Purpose                                             |
| ------------------------ | --------------------------------------------------- |
| `GROQ_BASE_URL`          | Groq's OpenAI-compatible endpoint                   |
| `API_KEY`                | Groq API key                                        |
| `MODEL_NAME`             | Model used for inference, e.g. `openai/gpt-oss-20b` |
| `MODEL_TEMPERATURE`      | Sampling randomness                                 |
| `MODEL_MAX_TOKEN`        | Maximum completion length                           |
| `MODEL_TOP`              | Nucleus sampling threshold                          |
| `MODEL_REASONING_EFFORT` | Reasoning level for supported models                |
| `MODEL_STREAM`           | Leave empty to receive a normal response object     |
| `MODEL_STOP`             | Optional stop sequence                              |

### From NLI to zero-shot classification

An NLI model receives a **premise** and a **hypothesis** and predicts one of three relationships: entailment, contradiction, or neutral.

The zero-shot pipeline reuses this idea for classification. For every candidate label it builds a hypothesis such as:

> _This example is positive._

It then measures how strongly the text entails each hypothesis and turns those scores into a ranked list of labels. That is why the model can classify sentiment without ever being trained on sentiment labels — it only needs to understand entailment.

The `typeform/distilbert-base-uncased-mnli` checkpoint is DistilBERT fine-tuned on the Multi-Genre Natural Language Inference (MNLI) dataset, which makes it suitable for this zero-shot setup.

---

## Project Structure

```text
sentiment analysis/
├── LLM.py          # Groq + OpenAI SDK, few-shot sentiment classification
├── NLI.py          # Transformers pipeline, zero-shot NLI classification
├── .env            # Local secrets and model settings (not committed)
├── .env.example    # Environment variable template
├── .gitignore      # Excludes .env from version control
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- A Groq API key for `LLM.py`
- Internet access for the first NLI model download (the model is cached locally afterward)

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
py -m pip install openai python-dotenv transformers torch
```

Tested with `openai 3.62.2`, `python-dotenv 1.2.4`, `transformers 5.25.1`, and `torch 2.15.0`.

### 3. Configure `.env`

Create a `.env` file next to the scripts:

```dotenv
GROQ_BASE_URL=https://api.groq.com/openai/v1
API_KEY=your_groq_api_key

MODEL_NAME=openai/gpt-oss-20b
MODEL_TEMPERATURE=0.1
MODEL_MAX_TOKEN=2048
MODEL_TOP=1
MODEL_REASONING_EFFORT=medium
MODEL_STREAM=
MODEL_STOP=none
```

> Make sure the variable is named `GROQ_BASE_URL` — that is the exact name the code reads.

### 4. Run a classifier

```powershell
py LLM.py
```

```text
Share your comment: I love this movie
sentiment: positive
```

```powershell
py NLI.py
```

```text
Share your comment: I love this movie
{'sequence': 'I love this movie', 'labels': ['positive', 'neutral', 'negative'], 'scores': [0.999..., 0.0004..., 0.0002...]}
```

The first run of `NLI.py` downloads the DistilBERT checkpoint (roughly a few hundred MB) into the Hugging Face cache. After that it runs locally.

---

## Notes and Limitations

- Both classifiers are **pretrained models used without fine-tuning**; the project focuses on prompting and inference rather than training.
- The LLM version requires network access and a valid API key. The NLI version runs locally after the model is downloaded.
- `MODEL_STREAM` should remain empty because the current LLM code reads a regular `response.choices[0]` result rather than iterating over a stream.
- NLI scores indicate the model's relative confidence across the candidate labels; they are not a guarantee of correctness.
- The LLM may phrase its answer differently if the prompt changes. The few-shot examples and low temperature keep the output close to `sentiment: <label>`.

---

## References

- [Groq API documentation](https://console.groq.com/docs)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
- [Hugging Face zero-shot classification pipeline](https://huggingface.co/docs/transformers/main_classes/pipelines#transformers.ZeroShotClassificationPipeline)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108)
- [A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference (MNLI)](https://arxiv.org/abs/1704.05426)
