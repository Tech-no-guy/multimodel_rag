# Multimodal RAG System

A simple application that allows you to chat with your documents (PDF, DOCX, PPTX) and images. It uses AI to understand both text and visuals simultaneously.

## 🧠 How It Works

This is a **Retrieval-Augmented Generation (RAG)** system. Here is the flow:

1.  **Ingestion:** When you upload a file, the system extracts the text and finds any images inside (like charts in a PDF).
2.  **Embedding:** * Text is converted into numbers (vectors) using a **HuggingFace** model.
    * Images are converted into vectors using **CLIP**.
3.  **Storage:** These vectors are saved in a local **Qdrant** database.
4.  **Retrieval:** When you ask a question, the system searches the database for the most relevant text and images.
5.  **Answer:** It sends your question + the retrieved text + the retrieved images to **Gemini 2.5 Flash**, which generates the final answer.

## 🤖 Models Used

* **LLM (The Brain):** Google Gemini 2.5 Flash
* **Text Embeddings:** BAAI/bge-small-en-v1.5 (runs locally)
* **Image Embeddings:** CLIP ViT-B/32 (runs locally)
* **Vector Database:** Qdrant (runs locally)

## ⚙️ Configuration

1.  **Get a Google API Key:**
    Go to Google AI Studio and create a free API key.

2.  **Create an Environment File:**
    Create a file named `.env` in the root folder and add your key:
    
    GOOGLE_API_KEY=AIzaSy_YOUR_API_KEY_HERE

3.  **Install Dependencies:**
    Open your terminal and run:
    
    pip install -r requirements.txt

## 🚀 How to Run

You can run the application using the included Python script:

python run.py

Alternatively, you can use the direct Streamlit command:

streamlit run app.py