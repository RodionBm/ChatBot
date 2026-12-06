# Gene-expression tumor classifier — Telegram bot

A Telegram bot that classifies tissue samples as **tumor** or **Normal** from
microarray gene-expression data. Send it a CSV file and it replies with a
prediction and confidence for every sample.

The model (`pipe.pkl`) is a scikit-learn pipeline — variance filter → standard
scaling → top-50 genes by ANOVA F-test → logistic regression — trained in
`skin_con.ipynb` on 36 samples (18 tumor, 18 normal) with 7,451 genes.
Nested cross-validation accuracy: about 96%.

> ⚠️ Experimental model trained on a very small dataset. It is reliable only for
> data from the same microarray platform and preprocessing. Not a medical diagnosis.

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Entry point: polls Telegram for messages |
| `Bot.py` | Telegram API calls, CSV validation, prediction |
| `pipe.pkl` | Trained model, label encoder and gene list |
| `skin_con.ipynb` | Data exploration, model comparison, training; saves `pipe.pkl` |
| `data.csv` | Training data (one row per sample, column `y` = label) |
| `test_files/` | Example inputs, valid and invalid, for trying the bot |

## Setup

1. Install Python 3.13 and the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Create a bot with [@BotFather](https://t.me/BotFather) and copy its token.
3. Copy `.env.example` to `.env` and paste the token in:
   ```
   TELEGRAM_BOT_TOKEN=123456:ABC...
   ```
   (Or set the `TELEGRAM_BOT_TOKEN` environment variable instead.)
4. Run the bot:
   ```
   python main.py
   ```

## Input format

A CSV with one row per sample and one column per gene, using the same 7,451
gene IDs as `data.csv`. An optional first column with no header is used as the
sample ID. Extra columns, such as `y`, are ignored.

Example reply:
```
patient_0: tumor (87%)
patient_20: Normal (78%)
```

The bot explains the problem when a file has missing genes, non-numeric values
or the wrong file type. Try the files in `test_files/`.

## Retraining

Run `skin_con.ipynb` from top to bottom. It writes a new `pipe.pkl`. Keep the
scikit-learn version in `requirements.txt` the same as the one used for
training, or the pickle may not load.
