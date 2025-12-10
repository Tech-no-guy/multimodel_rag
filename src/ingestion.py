import os
import shutil
import fitz  
import docx2txt
from pptx import Presentation
from PIL import Image
import io
import qdrant_client
from llama_index.core import SimpleDirectoryReader, StorageContext, Settings, Document
from llama_index.core.indices import MultiModalVectorStoreIndex, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.clip import ClipEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.gemini import Gemini
from src.config import GOOGLE_API_KEY, LLM_MODEL_NAME



def save_image_as_png(image_bytes, output_path):
    """
    Converts any image byte stream to a standard PNG format 
    compatible with Gemini (RGB mode).
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(output_path, format="PNG")
        return True
    except Exception as e:
        print(f"Skipping corrupt/unsupported image: {e}")
        return False

def extract_from_pdf(file_path, img_output_dir):
    """Extracts text via LlamaIndex and converts all images to PNG."""
    
    if not os.path.exists(img_output_dir): os.makedirs(img_output_dir)
    doc = fitz.open(file_path)
    
    for i, page in enumerate(doc):
        image_list = page.get_images(full=True)
        for j, img in enumerate(image_list):
            xref = img[0]
            base = doc.extract_image(xref)
            image_bytes = base["image"]
            
            
            image_filename = f"page_{i}_img_{j}.png"
            output_path = os.path.join(img_output_dir, image_filename)
            
            save_image_as_png(image_bytes, output_path)
    
    
    return SimpleDirectoryReader(input_files=[file_path]).load_data()

def extract_from_docx(file_path, img_output_dir):
    text = docx2txt.process(file_path)
    return [Document(text=text, metadata={"file_name": os.path.basename(file_path)})]

def extract_from_pptx(file_path, img_output_dir):
    prs = Presentation(file_path)
    text_content = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text_content.append(shape.text)
    return [Document(text="\n".join(text_content), metadata={"file_name": os.path.basename(file_path)})]

def process_image_file(file_path, img_output_dir):
    """Reads an uploaded image, converts to PNG, and saves it."""
    if not os.path.exists(img_output_dir): os.makedirs(img_output_dir)
    
    try:
        with open(file_path, "rb") as f:
            image_bytes = f.read()
            
        filename = os.path.splitext(os.path.basename(file_path))[0] + ".png"
        output_path = os.path.join(img_output_dir, filename)
        
        save_image_as_png(image_bytes, output_path)
    except Exception as e:
        print(f"Error processing image file: {e}")
        
    return [] 



def build_index(data_dir="data", storage_dir="storage"):
    print("--- 1. Setting Up Global Models ---")
    text_embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    llm = Gemini(model=LLM_MODEL_NAME, api_key=GOOGLE_API_KEY)
    Settings.embed_model = text_embed_model
    Settings.llm = llm

    print("--- 2. Processing Files ---")
    text_documents = []
    img_output_dir = "data_images"
    if os.path.exists(img_output_dir): shutil.rmtree(img_output_dir)
    os.makedirs(img_output_dir) 
    
    for filename in os.listdir(data_dir):
        file_path = os.path.join(data_dir, filename)
        ext = filename.lower().split('.')[-1]
        
        try:
            if ext == 'pdf':
                text_documents.extend(extract_from_pdf(file_path, img_output_dir))
            elif ext in ['docx', 'doc']:
                text_documents.extend(extract_from_docx(file_path, img_output_dir))
            elif ext in ['pptx', 'ppt']:
                text_documents.extend(extract_from_pptx(file_path, img_output_dir))
            elif ext in ['jpg', 'jpeg', 'png', 'webp']:
                process_image_file(file_path, img_output_dir)
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    
    image_documents = []
    if os.path.exists(img_output_dir) and len(os.listdir(img_output_dir)) > 0:
        
        
        image_documents = SimpleDirectoryReader(img_output_dir).load_data()

    has_images = len(image_documents) > 0
    print(f"Stats: {len(text_documents)} Text Chunks | {len(image_documents)} Images Found")

    print("--- 3. Creating Database ---")
    client = qdrant_client.QdrantClient(path=storage_dir)
    
    try:
        text_store = QdrantVectorStore(client=client, collection_name="text_collection")
        
        if has_images:
            print("Mode: Multimodal")
            image_store = QdrantVectorStore(client=client, collection_name="image_collection")
            storage_context = StorageContext.from_defaults(vector_store=text_store, image_store=image_store)
            
            MultiModalVectorStoreIndex.from_documents(
                text_documents + image_documents,
                storage_context=storage_context,
                embed_model=text_embed_model,
                image_embed_model=ClipEmbedding()
            )
        else:
            print("Mode: Text-Only")
            storage_context = StorageContext.from_defaults(vector_store=text_store)
            VectorStoreIndex.from_documents(
                text_documents,
                storage_context=storage_context,
                embed_model=text_embed_model
            )
        print("--- Indexing Success ---")
        
    finally:
        print("--- Closing Database Connection ---")
        client.close()