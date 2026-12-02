# Multilingual Pre-Submission Moderation of Hate and Controversial Content with Severity-Aware Explanations

A B.Tech final-year project that screens comments in English, Hindi, and Telugu before posting. The Streamlit app combines a fine-tuned XLM-RoBERTa classifier with a keyword lexicon to assign a severity level and explain why a comment was flagged.

## Demo

[Watch the original project demo (2:31)](docs/Demo_Video.mp4)

The video shows the interface used during the original project demonstration.

### English example — Severity 2

The app flagged the comment as Hate / Discriminatory and displayed an explanation with a prompt to revise it before posting.

![English moderation result showing severity 2 and an explanation popup](docs/english-severity-2.png)

### Hindi example — Severity 1

The final result was Offensive. The lexicon matched a community-related term, and the app prompted the user to revise the comment.

![Hindi moderation result showing the explanation and revision prompt](docs/hindi-explanation.png)

### Telugu example — Severity 3

The trained model classified the comment as Severe Threat / Violence. The lexicon found no match, so the final severity stayed at 3.

![Telugu moderation result showing severity 3 and technical diagnostics](docs/telugu-result.png)

## How It Works

1. **Detect the language.** The app checks for Telugu and Devanagari characters and uses `langdetect` as a fallback for longer inputs.
2. **Classify the comment.** The tokenizer prepares the input for XLM-RoBERTa. The model produces probabilities for four severity classes and selects the class with the highest probability.
3. **Check the keyword lexicon.** The app scans `controversy_lexicon.csv` for the first matching term. A match contributes a score of 1, and no match contributes 0.
4. **Calculate the final severity.** The app takes the higher of the model’s predicted class and the lexicon score. A keyword match can raise a Safe prediction to Offensive. Hate / Discriminatory and Severe Threat / Violence predictions come from the trained model.
5. **Show the result.** The interface displays a severity gauge and an explanation for flagged comments. The technical diagnostics show the model prediction, class probabilities, and final severity.

| Score | Severity |
| --- | --- |
| 0 | Safe |
| 1 | Offensive |
| 2 | Hate / Discriminatory |
| 3 | Severe Threat / Violence |

## Tech Stack

| Technology | Role |
| --- | --- |
| Python and Streamlit | Application logic and user interface |
| PyTorch and Hugging Face Transformers | XLM-RoBERTa inference |
| Pandas | Loading the keyword lexicon |
| langdetect | Language detection |
| Plotly | Severity gauge |

## Running Locally

The trained model weights are stored separately. To run predictions, you’ll need access to the complete `Final_Model_2/` folder and `controversy_lexicon.csv`. Place both beside `app.py`. The original training dataset is unnecessary for inference.

With those files in place, run these commands from the project folder in PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Limitations

- The lexicon uses substring matching. A term inside a longer word or in a neutral discussion can trigger a flag.
- The model input is limited to 128 tokens. The lexicon scans the full comment.
- The displayed neural model confidence is the probability assigned to the model’s predicted class before the lexicon rule is applied.