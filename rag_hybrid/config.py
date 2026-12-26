import os

# Chunking Configuration
# Both values are subword tokens of the embedding model, not words.
# all-MiniLM-L6-v2 truncates at 256 tokens (including 2 special tokens). The
# cross-encoder truncates at 512 for query + chunk + 3 special tokens.
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40

# Retrieval Configuration
TOP_K_LEXICAL = 20
TOP_K_SEMANTIC = 20
TOP_K_FUSED = 20
TOP_K_RERANK = 5

# RRF Configuration
RRF_K = 60

# Model Configuration
# Full Hub ID, so that AutoTokenizer can resolve it as well as SentenceTransformer
# The environment variable lets you point the app at a fine-tuned copy (see finetune.py)
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL_NAME = "gemini-3.8-flash"

# Generation Configuration
# Assuming GOOGLE_API_KEY is available in environment
# Gemini 3.8 Flash ignores temperature, so answers can vary between runs
GENERATION_TEMPERATURE = 0.2
# Thinking tokens count against this limit, so a small value can leave no room for the answer
MAX_OUTPUT_TOKENS = 4096

# Generator backend: "gemini" or "local"
GENERATOR_BACKEND = "gemini"

# Local (open-weight) generator
LOCAL_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_MODEL_REVISION = "main"  # Set to a commit hash to pin the weights
LOCAL_DEVICE = "auto"  # "auto", "cuda" or "cpu"
LOCAL_MAX_NEW_TOKENS = 512

# Groundedness verifier ("auto", "cuda", or "cpu"; auto uses GPU if available with CPU fallback)
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
NLI_DEVICE = os.environ.get("NLI_DEVICE", "auto")

# Persistence directory for saved chunks and cached embeddings (set to "" to disable)
PERSIST_DIR = os.environ.get("RAG_DATA_DIR", "data")
