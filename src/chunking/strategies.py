"""Document chunking strategies."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, List

from langchain.text_splitter import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    """A document chunk with metadata."""
    text: str
    source: str
    index: int
    start_char: int
    end_char: int


class ChunkingStrategy(ABC):
    """Abstract base class for chunking strategies."""
    
    @abstractmethod
    def chunk(self, text: str, source: str = "") -> List[Chunk]:
        """Split text into chunks."""
        pass


class FixedSizeChunking(ChunkingStrategy):
    """Fixed-size chunking with overlap."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def chunk(self, text: str, source: str = "") -> List[Chunk]:
        """Split text into fixed-size chunks."""
        docs = self.splitter.create_documents([text])
        chunks = []
        char_pos = 0
        
        for i, doc in enumerate(docs):
            chunk_text = doc.page_content
            # Find actual position in original text
            start = text.find(chunk_text, char_pos)
            if start == -1:
                start = char_pos
            end = start + len(chunk_text)
            char_pos = end - self.chunk_overlap
            
            chunks.append(Chunk(
                text=chunk_text,
                source=source,
                index=i,
                start_char=start,
                end_char=end
            ))
        
        return chunks


class SemanticChunking(ChunkingStrategy):
    """Semantic chunking based on sentence boundaries and topic shifts."""
    
    def __init__(self, max_chunk_size: int = 512, min_chunk_size: int = 100):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
    
    def chunk(self, text: str, source: str = "") -> List[Chunk]:
        """Split text into semantic chunks."""
        import re
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = []
        current_size = 0
        char_pos = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # Start new chunk if current would exceed max size
            if current_size + sentence_size > self.max_chunk_size and current_size >= self.min_chunk_size:
                chunk_text = " ".join(current_chunk)
                start = text.find(chunk_text, char_pos)
                if start == -1:
                    start = char_pos
                end = start + len(chunk_text)
                
                chunks.append(Chunk(
                    text=chunk_text,
                    source=source,
                    index=chunk_index,
                    start_char=start,
                    end_char=end
                ))
                chunk_index += 1
                char_pos = end
                current_chunk = [sentence]
                current_size = sentence_size
            else:
                current_chunk.append(sentence)
                current_size += sentence_size + 1  # +1 for space
        
        # Add final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            start = text.find(chunk_text, char_pos)
            if start == -1:
                start = char_pos
            end = start + len(chunk_text)
            
            chunks.append(Chunk(
                text=chunk_text,
                source=source,
                index=chunk_index,
                start_char=start,
                end_char=end
            ))
        
        return chunks


class ChunkingRegistry:
    """Registry of available chunking strategies."""
    
    _strategies = {
        "fixed": FixedSizeChunking,
        "semantic": SemanticChunking,
    }
    
    @classmethod
    def get(cls, name: str, **kwargs) -> ChunkingStrategy:
        """Get a chunking strategy by name."""
        if name not in cls._strategies:
            raise ValueError(f"Unknown chunking strategy: {name}. Available: {list(cls._strategies.keys())}")
        return cls._strategies[name](**kwargs)
    
    @classmethod
    def list(cls) -> List[str]:
        """List available strategy names."""
        return list(cls._strategies.keys())
