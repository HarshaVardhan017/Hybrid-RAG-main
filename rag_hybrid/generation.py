"""
Answer generation with Gemini or a local open-weight model. Both get the same prompt.

The Gemini SDK (google-genai) is imported only when the Gemini backend is used,
so the local backend works without it.
"""
import time
from typing import List, Optional, Tuple

from rag_hybrid.config import (
    GEMINI_MODEL_NAME, GENERATION_TEMPERATURE, MAX_OUTPUT_TOKENS, GENERATOR_BACKEND,
    LOCAL_MODEL_NAME, LOCAL_MODEL_REVISION, LOCAL_DEVICE, LOCAL_MAX_NEW_TOKENS,
)
from rag_hybrid.utils import get_logger
from rag_hybrid.storage import storage

logger = get_logger(__name__)

BACKENDS = ("gemini", "local")
ANSWER_STYLES = ("cited", "short")

SHORT_ANSWER = ("Instructions:\nReply with only the answer (a name, date, number, short phrase, yes or no), "
                "with no explanation and no citations. ")

class GenerationError(RuntimeError):
    """No answer could be generated. The message is safe to show to the user."""

def build_prompt(query: str, retrieved_chunk_ids: Optional[List[int]],
                 answer_style: str = "cited") -> Tuple[str, str]:
    """
    Builds the prompt shared by every backend.

    Args:
        query: The user's question.
        retrieved_chunk_ids: Chunk IDs to use as context, or None to answer
            from the model's own knowledge (llm_only mode).
        answer_style: "cited" for full answers with chunk citations, or "short"
            for the bare answer (used to score against HotpotQA).

    Returns:
        (system_instruction, user_prompt)
    """
    if retrieved_chunk_ids is None:
        return ("You are a precise question answering assistant.",
                f"Question:\n{query}\n\n" + (
                    SHORT_ANSWER + "If you don't know, reply: unknown." if answer_style == "short"
                    else "Instructions:\nIf you don't know the answer, say so."))

    context_str = ""
    for chunk_id in retrieved_chunk_ids:
        chunk = storage.get_chunk(chunk_id)
        if chunk:
            context_str += f"[Chunk ID {chunk_id}]\n{chunk['text']}\n\n"

    if not context_str.strip():
        raise GenerationError("No context retrieved to answer the question.")

    return ("You are a precise question answering assistant. Use only the provided context.",
            f"Context:\n{context_str}Question:\n{query}\n\n" + (
                SHORT_ANSWER + "If the context is not enough, reply: unknown." if answer_style == "short"
                else "Instructions:\nCite chunk IDs. If insufficient information, say so."))

GEMINI_MAX_RETRIES = 2
GEMINI_RETRY_BACKOFF_SECONDS = 0.5
_TRANSIENT_MARKERS = ("429", "503", "504", "rate limit", "resource_exhausted", "unavailable", "timeout", "temporarily")

def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)

def _generate_gemini(api_key: str, system: str, user: str) -> str:
    """
    Calls Gemini with a client created for this request only, so the key of one
    user is never stored in global state that another request could pick up.
    Retries transient 429/503/timeout errors briefly with exponential backoff.
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError as e:
        raise GenerationError(
            "The Gemini backend needs the google-genai package. "
            "Install it with: pip install google-genai"
        ) from e

    client = genai.Client(api_key=api_key.strip())
    try:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=GENERATION_TEMPERATURE,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        for attempt in range(GEMINI_MAX_RETRIES + 1):
            try:
                response = client.models.generate_content(
                    model=GEMINI_MODEL_NAME,
                    contents=user,
                    config=config,
                )
                break
            except Exception as e:
                if attempt < GEMINI_MAX_RETRIES and _is_transient_error(e):
                    delay = GEMINI_RETRY_BACKOFF_SECONDS * (2 ** attempt)
                    logger.warning(f"Transient Gemini error (attempt {attempt + 1}): {e}. Retrying in {delay:.1f}s.")
                    time.sleep(delay)
                    continue
                raise
    finally:
        client.close()

    if not response.text:
        # Blocked prompts and answers cut off by the token limit come back without text
        candidates = response.candidates or []
        reason = candidates[0].finish_reason if candidates else None
        raise GenerationError(
            "Error during generation: Gemini returned no text"
            + (f" (finish reason: {reason})." if reason else ".")
        )
    return response.text

class LocalGenerator:
    """
    Open-weight chat model run with Hugging Face Transformers.
    Loaded on first use, with greedy decoding so that runs are repeatable.
    """
    def __init__(self):
        self.model = None
        self.tokenizer = None

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = LOCAL_DEVICE
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading local model {LOCAL_MODEL_NAME} on {device}")
        tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_NAME, revision=LOCAL_MODEL_REVISION)
        model = AutoModelForCausalLM.from_pretrained(
            LOCAL_MODEL_NAME,
            revision=LOCAL_MODEL_REVISION,
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )
        try:
            model.to(device)
        except torch.cuda.OutOfMemoryError:
            logger.warning("Not enough GPU memory for the local model. Falling back to CPU.")
            model = model.to("cpu").float()
            torch.cuda.empty_cache()

        model.eval()
        self.tokenizer, self.model = tokenizer, model

    def generate(self, system: str, user: str) -> str:
        import torch

        if self.model is None:
            self._load()

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=LOCAL_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

# Global local generator instance (the model itself loads on first use)
local_generator = LocalGenerator()

def generate_answer(api_key: str, query: str, retrieved_chunk_ids: Optional[List[int]],
                    backend: str = GENERATOR_BACKEND, answer_style: str = "cited") -> str:
    """
    Generates an answer, based solely on the provided chunk IDs if given.
    
    Args:
        api_key: The Gemini API key. Ignored by the local backend.
        query: The user's question.
        retrieved_chunk_ids: See build_prompt.
        backend: "gemini" or "local".
        answer_style: See build_prompt.
        
    Returns:
        The generated answer string.

    Raises:
        GenerationError: If no answer could be generated.
    """
    if backend == "gemini" and not (api_key and api_key.strip()):
        logger.error("API Key not provided.")
        raise GenerationError("Error: Gemini API Key is missing. Please provide it in the UI.")

    system, user = build_prompt(query, retrieved_chunk_ids, answer_style)

    try:
        if backend == "local":
            answer = local_generator.generate(system, user)
        else:
            answer = _generate_gemini(api_key, system, user)
    except GenerationError:
        raise
    except Exception as e:
        logger.error(f"Error during {backend} generation: {e}")
        hint = ' Set LOCAL_DEVICE = "cpu" in config.py.' if backend == "local" and "out of memory" in str(e).lower() else ""
        raise GenerationError(f"Error during generation: {e}{hint}") from e

    if not answer:
        raise GenerationError("Error during generation: the model returned no text.")
    return answer
