# EnterpriseMind AI

A Streamlit app that extracts text from a PDF, retrieves relevant passages with
sentence embeddings, and uses Groq to answer questions grounded in those
passages.

## Run locally

1. Use Python 3.10 or newer and create/activate a virtual environment.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Add your Groq API key to `.env`:

   ```text
   GROQ_API_KEY=your_groq_api_key
   ```

4. Start the app:

   ```powershell
   streamlit run app.py
   ```

The sentence-transformer model is downloaded the first time the app builds a
vector store. Scanned PDFs without an embedded text layer need OCR before they
can be searched.
