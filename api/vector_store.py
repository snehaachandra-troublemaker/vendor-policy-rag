"""
FAISS-based vector store for semantic search.
YOU wrote this - you understand every line.
"""

import faiss
import numpy as np
import pickle
import os
from pathlib import Path
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

class VectorStore:
    """
    Vector database using FAISS for similarity search.
    
    Why FAISS?
    - Facebook's library, industry standard
    - Fast (<1ms for 10K vectors)
    - Works locally (no API calls/costs)
    - Production-ready
    """
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = None
        self.chunks = []
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
    
    def build_index(self, chunks: List[Dict[str, Any]]):
        """
        Create FAISS index from document chunks.
        
        Index type: IndexFlatL2 (brute force, exact search)
        Alternative: IndexIVFFlat (faster but approximate)
        
        For 1000s of chunks: Flat is fine
        For millions: Need IVF
        """
        print("Building FAISS index...")
        self.chunks = chunks

        # Extract embeddings
        embeddings = np.array([chunk["embedding"] for chunk in chunks]).astype('float32')
        
        # Create FAISS index
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings)

        print(f"FAISS index built with {self.index.ntotal} vectors")
    
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Semantic search for relevant chunks.
        
        Args:
            query: User's question
            top_k: Number of results to return
        
        Returns:
            List of {chunk, score, rank} dictionaries
        """
        #Generate embedding for the query
        query_embedding = self.model.encode([query])[0].astype('float32')
        query_embedding = np.array([query_embedding])
        
        #Perform search
        distances, indices = self.index.search(query_embedding, k)

        #Format results
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            # Convert L2 distance to similarity score (0-1)
            # Smaller distance = more similar
            similarity = 1 / (1 + distance)

            if idx != -1:
                results.append({
                    "chunk": self.chunks[idx],
                    "score": float(similarity),
                    "distance": float(distance),
                    "rank": i + 1
                })
        return results

    def explain_retrieval(self, query: str, results: List[Dict[str, Any]]) -> str:
        """
        Explain WHY these chunks were retrieved.
        Shows reasoning ability.
        """
        explanation = f"Query: {query}\n\n"
        explanation += f"Retrieved {len(results)} most relevant policy sections:\n\n"

        for r in results:
            chunk = r["chunk"]
            explanation += f"Rank #{r['rank']} (similarity: {r['score']:.3f})\n"
            explanation += f"  Policy: {chunk['metadata']['policy_type']}\n"
            explanation += f"  Section: {chunk['section']}\n"
            explanation += f"  Preview: {chunk['text'][:150]}...\n\n"
        
        return explanation
    
    def save(self, filepath: str = "embeddings/vector_store.pkl"):
        """Save FAISS index"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, filepath.replace(".pkl", ".index"))

        # Save chunks
        with open(filepath, "wb") as f:
            pickle.dump(self.chunks, f)
            
        print(f"Vector store saved to {filepath}")
    
    def load(self, filepath: str = "embeddings/vector_store.pkl"):
        """Load FAISS index"""
        #Load FAISS index
        self.index = faiss.read_index(filepath.replace(".pkl", ".index"))
        
        #Load chunks
        with open(filepath, "rb") as f:
            self.chunks = pickle.load(f)

        print(f"Vector store loaded from {filepath}")

#Test
if __name__ == "__main__":
    from document_processor import DocumentProcessor
    
    # Process documents
    processor = DocumentProcessor()
    chunks = processor.process_all_policies()
    
    # Build vector store
    store = VectorStore()
    store.build_index(chunks)
    
    # Test searches
    test_queries = [
        "What is the payment terms for vendors?",
        "How long does P2P take?",
        "What happens if an invoice is past due?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        results = store.search(query, k=3)
        print(store.explain_retrieval(query, results))
    
    # Save for later use
    store.save()