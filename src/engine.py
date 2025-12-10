import qdrant_client
from llama_index.core import Settings
from llama_index.core.indices import MultiModalVectorStoreIndex, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.clip import ClipEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.multi_modal_llms.gemini import GeminiMultiModal
from llama_index.core.query_engine import SimpleMultiModalQueryEngine
from src.config import LLM_MODEL_NAME, GOOGLE_API_KEY

def get_rag_engine(storage_dir="storage"):
   
    text_embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.embed_model = text_embed_model


    client = qdrant_client.QdrantClient(path=storage_dir)
    collections = [c.name for c in client.get_collections().collections]
    has_images = "image_collection" in collections
    
  
    gemini_mm_llm = GeminiMultiModal(model_name=LLM_MODEL_NAME, api_key=GOOGLE_API_KEY)

    if has_images:
        text_store = QdrantVectorStore(client=client, collection_name="text_collection")
        image_store = QdrantVectorStore(client=client, collection_name="image_collection")
        
        index = MultiModalVectorStoreIndex.from_vector_store(
            vector_store=text_store,
            image_vector_store=image_store,
            embed_model=text_embed_model,
            image_embed_model=ClipEmbedding()
        )
        
        retriever = index.as_retriever(similarity_top_k=3, image_similarity_top_k=2)
        return SimpleMultiModalQueryEngine(retriever=retriever, multi_modal_llm=gemini_mm_llm)

    else:
        text_store = QdrantVectorStore(client=client, collection_name="text_collection")
        index = VectorStoreIndex.from_vector_store(
            vector_store=text_store,
            embed_model=text_embed_model
        )
        return index.as_query_engine(llm=gemini_mm_llm, similarity_top_k=3)