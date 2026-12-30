# Ask your PDF

Upload PDFs, ask questions, get answers with page references. Runs on free services only.

## How it works

1. **Read**: extract text from each page; scanned pages go through OCR (Tesseract).
2. **Chunk**: split each page into overlapping passages of about 180 words.
3. **Embed**: turn each passage into a vector with a small model that runs inside the app.
4. **Search**: combine meaning search (vectors) and keyword search (BM25), keep the best 8 passages.
5. **Answer**: send those passages to Gemini, or Groq if Gemini fails, with orders to cite and not guess.

## Deploy

1. Get a Gemini key at https://aistudio.google.com and a Groq key at https://console.groq.com.
   Do not enable billing on either.
2. Create a **public** GitHub repository and upload everything in this folder.
   Never upload your keys.
3. At https://share.streamlit.io sign in with GitHub, choose **Create app**, and pick the repository.
   Main file: `app.py`. In Advanced settings choose Python 3.12 and paste this under Secrets:

   ```toml
   GEMINI_API_KEY = "your-gemini-key"
   GROQ_API_KEY = "your-groq-key"
   ```

4. Press **Deploy**, then share the `https://....streamlit.app` link.

## Run on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

Put the same two key lines in `.streamlit/secrets.toml` (already ignored by git).
Scanned PDFs also need Tesseract installed on your computer.

## Settings to change

| What | Where |
|---|---|
| Model names (if a free model is retired) | `PROVIDERS` in `rag.py` |
| Page and OCR limits, passage size, number of passages | top of `rag.py` |
| Questions per visitor, files per upload | top of `app.py` |
| Upload size (25 MB) | `.streamlit/config.toml` |
