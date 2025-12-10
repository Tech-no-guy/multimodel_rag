import streamlit as st
import os
import shutil
import gc
import time
from src.ingestion import build_index
from src.engine import get_rag_engine

st.set_page_config(layout="wide", page_title="Multimodal RAG System")

st.title("Multimodal RAG System")
st.markdown("""
**How to use:**
1. Upload your documents (PDF, DOCX, PPTX) or images (JPG, PNG) in the sidebar.
2. Click 'Process & Index' to analyze the content.
3. Once indexing is complete, ask questions about your documents in the chat below.
""")

@st.cache_resource(show_spinner=False)
def load_engine_cached():
    try:
        if not os.path.exists("storage"):
            return None
        return get_rag_engine()
    except Exception:
        return None

with st.sidebar:
    st.header("Document Upload")
    uploaded_files = st.file_uploader(
        "Upload files", 
        type=["pdf", "docx", "pptx", "jpg", "png", "jpeg"],
        accept_multiple_files=True
    )
    
    if st.button("Process & Index", type="primary"):
        if uploaded_files:
            with st.status("Processing files...", expanded=True) as status:
                st.cache_resource.clear()
                del load_engine_cached
                gc.collect()
                time.sleep(1)
                
                if os.path.exists("data"): shutil.rmtree("data")
                if os.path.exists("storage"): shutil.rmtree("storage")
                if os.path.exists("data_images"): shutil.rmtree("data_images")
                os.makedirs("data")
                
                st.write(f"Saving {len(uploaded_files)} files...")
                for uploaded_file in uploaded_files:
                    file_path = os.path.join("data", uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                
                st.write("Extracting content and building index...")
                try:
                    build_index()
                    status.update(label="Indexing Complete", state="complete", expanded=False)
                    st.success("System is ready")
                    time.sleep(1)
                    st.rerun()
                    
                except Exception as e:
                    status.update(label="Processing Failed", state="error")
                    st.error(f"Error: {e}")
        else:
            st.warning("Please upload at least one file.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "images" in message:
            for img in message["images"]:
                if os.path.exists(img): st.image(img, width=300)

if prompt := st.chat_input("Enter your query here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        engine = load_engine_cached()
        
        if not os.path.exists("storage") or engine is None:
            st.error("Index not found. Please process documents first.")
        else:
            with st.spinner("Generating response..."):
                try:
                    response = engine.query(prompt)
                    st.markdown(response.response)
                    
                    retrieved_imgs = []
                    if hasattr(response, 'metadata') and response.metadata:
                        if "image_nodes" in response.metadata:
                            for node in response.metadata["image_nodes"]:
                                if "file_path" in node.metadata:
                                    img_path = node.metadata["file_path"]
                                    retrieved_imgs.append(img_path)
                                    st.image(img_path, width=300)
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response.response,
                        "images": retrieved_imgs
                    })
                except Exception as e:
                    st.error(f"Error: {e}")