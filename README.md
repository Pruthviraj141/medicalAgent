# MedBuddy

A medical information chatbot prototype that explores retrieval-augmented generation (RAG) and conversation memory. It retrieves relevant material from a local knowledge base to support its responses.

## Project overview

- FastAPI backend and a browser-based chat interface.
- Hybrid retrieval using ChromaDB, sentence embeddings and BM25.
- Configurable LLM provider, with optional local model support.
- Session memory and Firebase Firestore integration.

## Local setup

```bash
python -m venv .venv
# Activate your virtual environment
pip install -r requirements.txt
python run_server.py
```

Configure `OPENROUTER_API_KEY` in your local environment if using OpenRouter. Firebase persistence requires the appropriate credentials, which must remain private. Open `http://127.0.0.1:8000/chat` after the server starts.

This project is for learning and experimentation. Its responses are not a medical diagnosis or a substitute for professional medical advice. Do not use real patient data in a development instance.
