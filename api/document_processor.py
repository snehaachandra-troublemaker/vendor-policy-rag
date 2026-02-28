"""
Document processor for vendor policy RAG system.
Handles loading, chunking, and embedding of policy documents.
"""

from pathlib import Path
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
#from langchain.text_splitter import RecursiveCharacterTextSplitter
import re 

class DocumentProcessor:
    "Process Policy documents for the RAG system"
    def __init__(self, policies_dir: str = "../data/policies", model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.policies_dir = Path(policies_dir)
    """  self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " "]
        ) """
    
    def load_policies(self) -> List[Dict[str, Any]]:
        """
        Load all policy documents.
        
        Returns:
            List of {policy_type, content, source_file} dicts
        """
        policies = []
        
        for policy_file in self.policies_dir.glob("*.txt"):
            # Extract policy type from filename
            policy_type = policy_file.stem.replace("_policy", "").upper()
            # Read content
            with open(policy_file, "r", encoding="utf-8") as f:
                content = f.read()
            
            policies.append({
                "policy_type": policy_type,
                "content": content,
                "source_file": str(policy_file)
            })
        
        return policies
    
    def chunk_documents(self, content: str, chunk_size: int = 400, chunk_overlap: int = 50) -> List[Dict[str, Any]]:
        """
        Split document into overlapping chunks.
        
        Why these sizes?
        - 400 words: Fits context window well, specific enough
        - 50 word overlap: Preserves context at boundaries
        
        Args:
            content: Full document text
            chunk_size: Words per chunk
            overlap: Overlapping words between chunks
        
        Returns:
            List of chunk dictionaries
        """
        # Clean content
        content = re.sub(r'\s+', ' ', content).strip()

        # Split into words
        words = content.split()
        
        chunks = []
        
        for i in range(0, len(words), chunk_size - chunk_overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)

            # Extract section if present (lines starting with number)
            section = self._extract_section(chunk_text)
            
            chunks.append({
                "text" : chunk_text,
                "word_count" : len(chunk_words),
                "section" : section,
                "chunk_index" : len(chunks)
            })
        
        return chunks
    
    def _extract_section(self, text: str) -> str:
        """Extract section number and title if present."""
        # Check for section header pattern (e.g., "1. Section Title")
        match = re.match(r'^(\d+\.\s+.*?)(\n|$)', text[:100])
        if match:
            return match.group(1).strip()
        
        # Check for common section keywords
        keywords = [
            "Introduction", "Scope", "Policy", "Procedure", "Guidelines",
            "Definitions", "Purpose", "Requirements", "Responsibilities",
            "Compliance", "Exceptions", "References", "Effective Date",
            "Review", "Contact"
        ]
        
        for keyword in keywords:
            if keyword in text:
                return keyword
        
        return "General"
    
    def create_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for all chunks.
        
        Uses sentence-transformers for semantic search.
        Model: all-MiniLM-L6-v2 (384 dimensions, fast)
        
        Args:
            chunks: List of chunk dictionaries
        
        Returns:
            Chunks with 'embedding' field added
        """
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding.tolist()
        
        return chunks
    
    def process_all_policies(self) -> List[Dict[str, Any]]:
        """
        Complete pipeline: load → chunk → embed.
        
        Returns:
            List of processed chunks with embeddings
        """
        print(f"Loading documents from {self.policies_dir}...")
        documents = self.load_policies()
        print(f"Loaded {len(documents)} documents")
        
        all_chunks = []
        for doc in documents:
            print(f"\nProcessing {doc['policy_type']}...")
            
            # Chunk
            chunks = self.chunk_documents(doc["content"])
            print(f"Created {len(chunks)} chunks")

            # Add metadata
            for chunk in chunks:
                chunk["metadata"] = {
                    "policy_type": doc["policy_type"],
                    "source_file": doc["source_file"]
                }
            
            all_chunks.extend(chunks)
        print("\nGenerating embeddings for all chunks...")
        embedded_docs = self.create_embeddings(all_chunks)
        print("Embeddings generated successfully")
        
        return embedded_docs

# Example usage
if __name__ == "__main__":
    processor = DocumentProcessor()
    
    # Process all policy documents
    embedded_docs = processor.process_all_policies()
    
    # Display sample document
    if embedded_docs:
        sample = embedded_docs[0]
        print("\nSample Document:")
        print(f"Policy Type: {sample['metadata']['policy_type']}")
        print(f"Section: {sample['section']}")
        print(f"Chunk Index: {sample['chunk_index']}")
        print(f"Text snippet: {sample['text'][:200]}...")
        print(f"Embedding Dimension: {len(sample['embedding'])}")
        print(f"Source: {sample['metadata']['source_file']}")