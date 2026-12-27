# Medical QA RAG Bot

A question-answering bot for medical questions. It finds the closest answers in a medical dataset, then uses a language model to write a short reply from them. This approach is called retrieval-augmented generation (RAG).

I built it as the final project of my machine learning internship at **Devsinc** (July to August 2025).

> For learning only. This is not medical advice.

## How it works

```mermaid
flowchart LR
    Q[Question] --> E[Embed<br>all-MiniLM-L6-v2]
    E --> F[Find the 3 closest<br>questions with FAISS]
    F --> P[Prompt = their answers<br>+ the question]
    P --> G[Flan-T5 writes<br>the reply]
```

1. **Clean the data:** 16,412 rows from MedQuAD become 14,322 unique questions, after removing empty and repeated rows and merging answers to the same question.
2. **Shorten the answers:** Llama 3 (through Groq) cuts 1,000 long answers down to the useful part.
3. **Search:** the 1,000 questions are turned into vectors and stored in FAISS.
4. **Answer:** the three closest answers go to Flan-T5 together with the question.

## Example

> **Question:** what is a1c?
>
> **Reply (shortened):** a blood test that measures your average blood glucose level over 3 months [...] with a normal level below 5.7% prediabetes between 5.7-6.4% and type 2 diabetes above 6.5%

Replies vary a little between runs because the model samples its words.

## Run it

You need Python 3.12. The first run downloads about 1 GB of models. No GPU or API key is needed.

```bash
git clone https://github.com/hasnainsaleem18/medical-qa-rag-bot.git
cd medical-qa-rag-bot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/3-rag-bot.ipynb
```

Run all cells, then change `user_query` in the last one to ask your own question.

## What's inside

| Path | What it is |
|---|---|
| `notebooks/1-data-cleaning.ipynb` | Cleans MedQuAD. Needs `data/medquad.csv` (not included, 23 MB) and a `GROQ_API_KEY` environment variable for the shortening step |
| `notebooks/2-fine-tuning.ipynb` | Fine-tuning experiment with LoRA, made for a Google Colab GPU |
| `notebooks/3-rag-bot.ipynb` | The bot |
| `data/final_dataset_cleaned.csv` | The 1,000 questions and answers the bot searches |
| `data/final_cleaned_answers.csv` | The same questions with long and shortened answers |
| `docs/project-notes.pdf` | My notes on the design choices |

## Limitations

- **Small knowledge base:** it covers 1,000 of the 14,322 questions, so it can answer confidently about something it has no data on.
- **Not measured yet:** there is no accuracy score. Some replies are too short, or drift to a neighbouring topic.
- **Fine-tuning did not work yet:** the gradients became `NaN` during training, so the adapter learned nothing. The bot uses the original `google/flan-t5-base`. The likely cause is half-precision (`fp16`) training, which T5 models handle badly.

## Data

[MedQuAD](https://github.com/abachaa/MedQuAD) by Asma Ben Abacha and Dina Demner-Fushman, licensed CC BY 4.0. Answers here were shortened and cleaned.

## Author

[Muhammad Hasnain Saleem](https://github.com/hasnainsaleem18)
