"""
RAG query engine combining retrieval + LLM generation.
This is YOUR production RAG implementation.
"""

from typing import List, Dict, Any
try:
    from .vector_store import VectorStore
except (ImportError, ValueError):
    from vector_store import VectorStore
import os
from openai import OpenAI

class RAGEngine:
    """
    Complete RAG system for vendor policy queries.
    
    Architecture:
    1. Retrieve relevant chunks (vector search)
    2. Construct prompt with context
    3. Generate answer (LLM)
    4. Add citations
    """

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = "llama-3.3-70b-versatile"
    
    def query(self, question: str, k: int = 5) -> Dict[str, Any]:
        """
        Answer vendor query using RAG.
        
        Args:
            question: Vendor's question
            k: Number of chunks to retrieve
        
        Returns:
            {answer, sources, retrieved_chunks, metadata}
        """
        
        # Step 1: Retrieve relevant chunks
        print("Retrieving relevant chunks...")
        retrieved_chunks = self.vector_store.search(question, k=k)
        
        if not retrieved_chunks:
            return {
                "answer": "No relevant policy sections found.",
                "citations": [],
                "confidence": 0.0
            }
        
        # Step 2: Build prompt
        prompt = self._build_prompt(question, retrieved_chunks)
        
        # Step 3: Generate answer with LLM
        print("Generating answer with LLM...")
        answer = self._generate_answer(prompt)
        
        # Step 4: Add citations
        sources = self._extract_citations(retrieved_chunks)
        
        # Step 5: Calculate confidence
        avg_score = sum(r["score"] for r in retrieved_chunks) / len(retrieved_chunks)
        confidence = min(1.0, 0.5 + (avg_score * 0.5))
        
        return {
            "answer": answer,
            "citations": sources,
            "confidence": confidence,
            "retrieved_chunks": retrieved_chunks
        }

    def _build_prompt(self, question: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Construct prompt with retrieved context.
        
        Prompt engineering:
        - Clear instructions
        - Structured context
        - Citation requirement
        """
        
        context = self._format_context(retrieved_chunks)

        prompt = f"""You are a helpful assistant answering vendor queries about company policies.
CONTEXT (Retrieved policy sections):
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer the question based ONLY on the provided context
2. Be specific and cite which policy section you're referencing
3. If the context doesn't contain the answer, say "I don't have that information in the policies provided"
4. Keep answer concise but complete (2-3 paragraphs max)
5. Include relevant details like timeframes, contact info, or process steps

ANSWER:"""
        return prompt
    
    def _format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks for prompt."""
        context_text = ""

        for i, r in enumerate(retrieved_chunks, 1):
            chunk = r["chunk"]
            citation_id = f"[cite:{i}]"
            
            context_text += f"""\n---\n{citation_id} Policy: {chunk['metadata']['policy_type']}
Section: {chunk['section']}
Text: {chunk['text']}
"""

        return context_text
    
    def _generate_answer(self, prompt: str) -> str:
        """
        Generate answer using OpenAI GPT-4.
        
        Why GPT-4?
        - Better reasoning than GPT-3.5
        - More accurate citations
        - Worth the cost for production
        
        Alternative: Use GPT-3.5 for cost savings
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful policy assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,  # Low temperature for factual consistency
            max_tokens=500
        )
        
        return response.choices[0].message.content.strip()
    
    def _extract_citations(self, retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract citation information from retrieved chunks."""
        citations = []
        for r in retrieved_chunks:
            chunk = r["chunk"]
            citations.append({
                "policy_type": chunk["metadata"]["policy_type"],
                "section": chunk["section"],
                "text": chunk["text"],
                "score": r["score"]
            })
        return citations

# Test
if __name__ == "__main__":
    try:
        from .vector_store import VectorStore
    except (ImportError, ValueError):
        from vector_store import VectorStore
    from dotenv import load_dotenv
    load_dotenv()
    
    # Load vector store
    store = VectorStore()
    try:
        store.load()
    except Exception as e:
        print(f"Could not load vector store: {e}")
        print("Please run vector_store.py first to build the index.")
        exit(1)
    
    # Create RAG engine
    engine = RAGEngine(store)
    
    test_queries = [
        "What is the payment terms for vendors?",
        "How long does P2P take?",
        "What happens if an invoice is past due?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"QUESTION: {query}")
        print('='*60)

        result = engine.query(query, k=3)
        
        print(f"\nANSWER:")
        print(result['answer'])
        
        print(f"\nCONFIDENCE: {result['confidence']:.2f}")
        
        print(f"\nRETRIEVED CHUNKS:")
        for chunk in result['retrieved_chunks']:
            print(f"  - {chunk['chunk']['metadata']['policy_type']} | {chunk['chunk']['section']} | {chunk['score']:.3f}")
        
        print(f"\nCITATIONS:")
        for citation in result['citations']:
            print(f"  - {citation['policy_type']} | {citation['section']} | {citation['score']:.3f}")
