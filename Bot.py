import io
import logging
import os
import pickle

import pandas as pd
import requests

log = logging.getLogger(__name__)

API_BASE = "https://api.telegram.org"
MAX_MESSAGE_LEN = 4096             # Telegram's limit for one text message
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024  # Bot API getFile limit
INDEX_COLUMNS = ("Unnamed: 0", "")  # unnamed index column written by DataFrame.to_csv
DISCLAIMER = (
    "Note: experimental model trained on only 36 samples. Results are reliable only for "
    "data from the same microarray platform and preprocessing as the training set. "
    "This is not a medical diagnosis."
)


class TelegramBot:
    def __init__(self, pipeline_path, token=None):
        self.token = token or _load_token()
        if not self.token:
            raise RuntimeError(
                "Telegram token not set: put TELEGRAM_BOT_TOKEN=<token> in a .env file next to "
                "Bot.py, or set the TELEGRAM_BOT_TOKEN environment variable."
            )
        self.url = f"{API_BASE}/bot{self.token}"
        self.file_url = f"{API_BASE}/file/bot{self.token}"
        self.session = requests.Session()

        with open(pipeline_path, "rb") as f:
            bundle = pickle.load(f)
        self.pipe = bundle["model"]
        self.le = bundle["label_encoder"]
        self.feature_names = list(bundle["feature_names"])

    # ---------- Telegram API ----------

    def get_updates(self, offset=None, timeout=180):
        params = {"timeout": timeout}
        if offset is not None:
            params["offset"] = offset + 1
        resp = self.session.get(self.url + "/getUpdates", params=params, timeout=timeout + 10)
        return resp.json()

    def send_message(self, msg, chat_id):
        """Send text, split into chunks under Telegram's limit. Never raises."""
        if not msg:
            return
        for chunk in _split_message(msg):
            try:
                resp = self.session.post(
                    self.url + "/sendMessage",
                    data={"chat_id": chat_id, "text": chunk},
                    timeout=10,
                )
                if not resp.json().get("ok"):
                    log.error("sendMessage failed: %s", resp.text)
            except (requests.RequestException, ValueError):
                log.exception("sendMessage to chat %s failed", chat_id)

    def download_file(self, file_id):
        info = self.session.get(
            self.url + "/getFile", params={"file_id": file_id}, timeout=10
        ).json()
        if not info.get("ok"):
            raise ValueError(info.get("description", "could not fetch the file from Telegram"))
        resp = self.session.get(f"{self.file_url}/{info['result']['file_path']}", timeout=30)
        resp.raise_for_status()
        return resp.content

    # ---------- bot logic ----------

    def choose_reply(self, message, chat_id):
        document = message.get("document")
        if document is None:
            self.send_message(
                "Send me a CSV file with gene-expression data: one row per sample, "
                f"one column per gene ({len(self.feature_names)} genes expected).",
                chat_id,
            )
            return

        name = document.get("file_name", "")
        if not name.lower().endswith(".csv"):
            self.send_message("Please send the data as a .csv file.", chat_id)
            return
        if document.get("file_size", 0) > MAX_DOWNLOAD_BYTES:
            self.send_message("The file is too large (Telegram bots can download up to 20 MB).", chat_id)
            return

        try:
            df = pd.read_csv(io.BytesIO(self.download_file(document["file_id"])))
            sample_ids = self._sample_ids(df)
            X = self._features(df)
            proba = self.pipe.predict_proba(X)
        except ValueError as e:  # covers pandas parse/decoding errors too
            self.send_message(f"Could not process the file: {e}", chat_id)
            return

        idx = proba.argmax(axis=1)
        labels = self.le.inverse_transform(idx)
        lines = [
            f"{sid}: {label} ({proba[i, j]:.0%})"
            for i, (sid, label, j) in enumerate(zip(sample_ids, labels, idx))
        ]
        self.send_message("\n".join(lines) + "\n\n" + DISCLAIMER, chat_id)

    def _features(self, df):
        if df.empty:
            raise ValueError("the file contains no samples")
        missing = [g for g in self.feature_names if g not in df.columns]
        if missing:
            raise ValueError(f"{len(missing)} required genes are missing, e.g. {missing[:5]}")
        X = df[self.feature_names].apply(pd.to_numeric, errors="coerce")
        bad = X.columns[X.isna().any()].tolist()
        if bad:
            raise ValueError(
                f"{len(bad)} gene columns contain empty or non-numeric values, e.g. {bad[:5]}"
            )
        return X.astype(float)

    @staticmethod
    def _sample_ids(df):
        for col in INDEX_COLUMNS:
            if col in df.columns:
                return [str(v) for v in df[col]]
        return [f"Sample {i + 1}" for i in range(len(df))]


def _load_token(name="TELEGRAM_BOT_TOKEN"):
    """Token from the environment, else from a .env file next to this script."""
    if os.environ.get(name):
        return os.environ[name].strip()
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.partition("=")
                if sep and key.strip() == name:
                    return value.strip().strip('"').strip("'")
    return None


def _split_message(text, limit=MAX_MESSAGE_LEN):
    chunks, current = [], ""
    for line in text.split("\n"):
        while len(line) > limit:  # a single overlong line
            chunks.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks
