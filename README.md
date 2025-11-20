# 🛡️ AI SOC Copilot (Hardened MVP)

The **AI SOC Copilot** is a modular, multi-provider security tool designed to enhance Security Operations Center (SOC) efficiency by leveraging Agentic AI and Retrieval-Augmented Generation (RAG). It provides analysts with AI-driven decision support, threat intelligence mapping, and automated query suggestions.

This version is a **Hardened MVP** featuring mandatory API key authentication, safe vector store loading (with checksum verification), asynchronous LLM calls with timeouts, and a flexible architecture supporting Google, Groq, and Hugging Face models.

##  Project Structure

```text
LLM_SOC_V5
├─ app.py
├─ data
│  └─ logs.db
├─ indexes
│  └─ mitre_bge_small_en_v1_5_enriched
│     ├─ current_1760635612
│     │  ├─ docs.jsonl
│     │  ├─ index.faiss
│     │  ├─ index_to_docstore_id.json
│     │  └─ manifest.json
│     └─ current_1760644260
│        ├─ docs.jsonl
│        ├─ index.faiss
│        ├─ index_to_docstore_id.json
│        └─ manifest.json
├─ pytest.ini
├─ README.md
├─ requirements.txt
├─ scripts
│  └─ build_mitre_index.py
├─ tests
│  ├─ test_app.py
│  ├─ test_loader.py
│  ├─ test_retriever.py
├─ ui.py
```


##  Getting Started

### 1.  Initial Setup

1.  **Clone the repository** (if you haven't already).
2.  **Create a virtual environment** and activate it.
3.  **Install dependencies**:

    ```bash
    pip install -r requirements.txt
    ```


4.  **Configure Environment Variables**:
    Create a file named `.env` in the project root and populate it with the necessary API keys and configuration settings.

    ```bash
    # --- API KEYS & TOKENS ---
    
    # Mandatory for API Security (Choose a strong, random key)
    SOC_API_KEY="YOUR_INTERNAL_SOC_API_KEY_HERE"
    
    # LLM Providers (Required for the providers you intend to use)
    GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
    GROQ_API_KEY="YOUR_GROQ_API_KEY"
    HF_TOKEN="YOUR_HUGGING_FACE_WRITE_TOKEN"
    
    # --- INDEX & MODEL CONFIGURATION ---
    
    # Vector index: set to a concrete subdir produced by scripts/build_mitre_index.py (contains manifest.json)
    INDEX_DIR="indexes/mitre_bge_small_en_v1_5_enriched/current_1760644260"
    
    # Embedding Model (Used to build/load the index)
    EMBED_MODEL=BAAI/bge-small-en-v1.5
    
    # Default LLM Model and Temperature
    LLM_MODEL=gemini-2.0-flash-lite-preview-02-05
    LLM_TEMPERATURE=0.2
    
    # Allowed base directory for loading the index (Security measure)
    ALLOWED_INDEX_BASE_DIR=indexes
    
    # --- SERVER & UI CONFIGURATION ---
    
    # Analyst role used for certain future logic
    ROLE=analyst 
    
    # Server base URL and port
    API_BASE=[http://127.0.0.1:8000](http://127.0.0.1:8000)
    
    # Optional performance/security limits
    REQUEST_TIMEOUT_SECONDS=20
    MAX_INPUT_CHARS=5000
    ENVIRONMENT=dev
    UI_SHARE=false
    ```

---

### 2.  Build/Verify the MITRE ATT&CK Index (Optional)

This step is only required if you need to **update the MITRE ATT&CK data** or **change the embedding model**. A pre-built index is included in the project under the `indexes/` directory.

To generate a new, safe FAISS index bundle:

```bash:disable-run
python scripts/build_mitre_index.py \
    --out-dir indexes/mitre_bge_small_en_v1_5_enriched \
    --sources enterprise mobile ics \
    --embed-model BAAI/bge-small-en-v1.5 \
    --chunk-size 1200 \
    --chunk-overlap 150 \
    --release-tag current
```
The script will create a new timestamped subdirectory (e.g., current_1760644260) containing the safe bundle (index, docs, and manifest.json with checksums). You must then update the INDEX_DIR in your .env file to point to this new directory.

### 3.  Run the Application
The application consists of two parts: the FastAPI API and the Gradio UI.

First part: Start the API (Backend) In a terminal at the repo root, run the Uvicorn server:

```Bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
Open http://127.0.0.1:8000/health to verify status: ok and check that the configuration (e.g., index_dir, llm_model_default) reflects your .env settings before invoking any protected endpoints.

second part: Launch the UI (Frontend) In a second terminal, run the Gradio interface:

```Bash
python ui.py
```

Open the printed local URL (e.g., http://127.0.0.1:7860) in a browser to access the interface. Remember to enter your SOC_API_KEY into the UI's API Key box to authorize requests!

### 🔑 API Key & Model Access Guide
1. Google (Gemini) - GOOGLE_API_KEY
How to Get It: Obtain your API key from the Google AI Studio or the Google Cloud Console.

Link: https://ai.google.dev/gemini-api/docs/api-key

Models: The application uses stable models like gemini-2.0-pro and gemini-2.0-flash.

2. Groq - GROQ_API_KEY
How to Get It: Generate an API key from the Groq Console.

Link: https://console.groq.com/keys

Models: Groq offers high-speed inference for models like Llama 3.1 and Mixtral.

3. Hugging Face - HF_TOKEN (Crucial Steps)
To use the Hugging Face provider, you must complete two crucial authorization steps:

A. Generate a Write Access Token
For the _HFAdapter to successfully authenticate for the Inference API, it often requires a higher privilege token.

How to Get It:

Go to your Hugging Face Settings -> Access Tokens.

Create a New Token.

Set the Role to write (a read token is often insufficient for API usage).

Link: https://huggingface.co/settings/tokens

B. Accept Gated Model Licenses
Models like meta-llama/Llama-3.1-70B-Instruct are gated and require you to manually accept their usage terms on the Hugging Face Hub, even with a write token.

How to Get Access:

Log into your Hugging Face account in your browser.

Visit the model page for each gated model.

Click "Access repository" and follow the prompts to read and Accept the terms of use.

Key Gated Models in ui.py:

Llama 3.1: https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct

CodeLlama: https://huggingface.co/codellama/CodeLlama-70b-Instruct-hf
