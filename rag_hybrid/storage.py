import json
import os
from typing import Dict, Any, List

CHUNKS_FILENAME = "chunks.json"

class DocumentStorage:
    """
    In-memory storage for document chunks, with optional JSON persistence
    and per-document listing/removal.
    """
    def __init__(self):
        self.chunks: Dict[int, Dict[str, Any]] = {}
        self.next_chunk_id = 0
        self.id_by_text: Dict[str, int] = {}

    def add_chunk(self, text: str, metadata: Dict[str, Any]) -> int:
        """
        Adds a new chunk to storage, unless the same text is already stored.
        
        Args:
            text: The chunk text.
            metadata: Metadata associated with the chunk.
            
        Returns:
            The chunk ID. For text already stored, the ID of the existing chunk.
        """
        if text in self.id_by_text:
            return self.id_by_text[text]
        chunk_id = self.next_chunk_id
        self.chunks[chunk_id] = {
            "chunk_id": chunk_id,
            "text": text,
            "metadata": metadata
        }
        self.next_chunk_id += 1
        self.id_by_text[text] = chunk_id
        return chunk_id

    def get_chunk(self, chunk_id: int) -> Dict[str, Any]:
        """
        Retrieves a chunk by ID.
        """
        return self.chunks.get(chunk_id)

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """
        Returns all chunks as a list.
        """
        return list(self.chunks.values())

    def list_documents(self) -> List[Dict[str, Any]]:
        """
        Returns a summary of indexed documents: document_name, source, chunks.
        """
        summary: Dict[tuple, int] = {}
        for chunk in self.chunks.values():
            meta = chunk.get("metadata", {})
            key = (meta.get("document_name", "Unknown"), meta.get("source", "UNKNOWN"))
            summary[key] = summary.get(key, 0) + 1
        return [
            {"document_name": name, "source": source, "chunks": count}
            for (name, source), count in sorted(summary.items())
        ]

    def remove_document(self, doc_name: str) -> int:
        """
        Removes all chunks belonging to doc_name. Returns the number of chunks removed.
        """
        to_remove = [
            cid for cid, chunk in self.chunks.items()
            if chunk.get("metadata", {}).get("document_name") == doc_name
        ]
        for cid in to_remove:
            removed = self.chunks.pop(cid)
            if self.id_by_text.get(removed["text"]) == cid:
                del self.id_by_text[removed["text"]]
        return len(to_remove)

    def save(self, directory: str):
        """
        Persists stored chunks to <directory>/chunks.json atomically.
        """
        os.makedirs(directory, exist_ok=True)
        target = os.path.join(directory, CHUNKS_FILENAME)
        tmp = f"{target}.tmp"
        payload = {
            "next_chunk_id": self.next_chunk_id,
            "chunks": list(self.chunks.values()),
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, target)

    def load(self, directory: str) -> bool:
        """
        Loads chunks from <directory>/chunks.json if present.
        Returns True if a saved file was loaded, False otherwise.
        """
        target = os.path.join(directory, CHUNKS_FILENAME)
        if not os.path.exists(target):
            return False
        with open(target, encoding="utf-8") as f:
            payload = json.load(f)
        self.clear()
        for chunk in payload.get("chunks", []):
            cid = int(chunk["chunk_id"])
            text = chunk["text"]
            self.chunks[cid] = {
                "chunk_id": cid,
                "text": text,
                "metadata": chunk.get("metadata", {}),
            }
            self.id_by_text[text] = cid
        max_id = max(self.chunks.keys(), default=-1)
        self.next_chunk_id = max(int(payload.get("next_chunk_id", 0)), max_id + 1)
        return True
    
    def clear(self):
        """
        Clears all chunks from storage.
        """
        self.chunks.clear()
        self.id_by_text.clear()
        self.next_chunk_id = 0

# Global storage instance
storage = DocumentStorage()
