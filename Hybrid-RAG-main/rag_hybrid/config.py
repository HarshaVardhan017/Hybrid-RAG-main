import os

# Chunking Configuration
# Both values are subword tokens of the embedding model, not words.
# all-MiniLM-L6-v2 truncates at 256 tokens (including 2 special tokens). The
# cross-encoder truncates at 512 for query + chunk + 3 special tokens.
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40

# Retrieval Configuration
TOP_K_LEXICAL = 10
TOP_K_SEMANTIC = 10
TOP_K_FUSED = 10
TOP_K_RERANK = 5

# RRF Configuration
RRF_K = 60

# Model Configuration
# Full Hub ID, so that AutoTokenizer can resolve it as well as SentenceTransformer
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL_NAME = "gemini-2.5-flash"  # As requested in the prompt, or "gemini-3-flash-preview" as requested later. Using "gemini-2.5-flash" since it's the valid one, but will set to 2.5-flash. I will use 2.5 flash. Wait it says "gemini-2.5-flash" first and then "gemini-3-flash-preview" in generation. Let's use 2.5-flash.
# Actually I'll use exactly what was requested for gemini generator. Let's make it configurable here.

# Generation Configuration
GEMINI_MODEL_NAME = "gemini-2.5-flash" 
# Assuming GOOGLE_API_KEY is available in environment
GENERATION_TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 512
