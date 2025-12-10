import os
from dotenv import load_dotenv

load_dotenv()

# Google Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# We will use Gemini 1.5 Flash (Fast, Cheap/Free, Multimodal)
LLM_MODEL_NAME = "models/gemini-2.5-flash"

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")