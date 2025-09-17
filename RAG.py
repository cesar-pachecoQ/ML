import os
import chromadb
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import ollama

class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_documents(self, file_paths: List[str]) -> List[Dict]:
        """Load documents from various file formats."""
        documents = []

        for file_path in file_paths:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()

            # Create document metadata
            doc = {
                'content': content,
                'source': file_path,
                'filename': os.path.basename(file_path)
            }
            documents.append(doc)

        return documents

    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """Split documents into smaller chunks for better retrieval."""
        chunks = []

        for doc in documents:
            content = doc['content']

            # Simple chunking strategy
            for i in range(0, len(content), self.chunk_size - self.chunk_overlap):
                chunk_content = content[i:i + self.chunk_size]

                chunk = {
                    'content': chunk_content,
                    'source': doc['source'],
                    'filename': doc['filename'],
                    'chunk_id': f"{doc['filename']}_{i}"
                }
                chunks.append(chunk)

        return chunks
    
class VectorStore:
    def __init__(self, collection_name: str = "documents"):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, chunks: List[Dict]):
        """Add document chunks to the vector database."""
        contents = [chunk['content'] for chunk in chunks]
        embeddings = self.embedding_model.encode(contents).tolist()

        ids = [chunk['chunk_id'] for chunk in chunks]
        metadatas = [
            {
                'source': chunk['source'],
                'filename': chunk['filename']
            } for chunk in chunks
        ]

        self.collection.add(
            embeddings=embeddings,
            documents=contents,
            metadatas=metadatas,
            ids=ids
        )

        print(f"Added {len(chunks)} chunks to vector database")

    def similarity_search(self, query: str, n_results: int = 5) -> List[Dict]:
        """Retrieve relevant documents based on similarity search."""
        query_embedding = self.embedding_model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results
        )

        return {
            'documents': results['documents'][0],
            'metadatas': results['metadatas'][0],
            'distances': results['distances'][0]
        }
    
class RAGApplication:
    def __init__(self, model_name: str = "llama3.2:3b"):
        self.model_name = model_name
        self.vector_store = VectorStore()
        self.document_processor = DocumentProcessor()

        # Ensure Ollama model is available
        self._setup_model()

    def _setup_model(self):
        """Download and setup the Ollama model if not available."""
        try:
            ollama.show(self.model_name)
        except:
            print(f"Downloading {self.model_name}...")
            ollama.pull(self.model_name)

    def ingest_documents(self, file_paths: List[str]):
        """Process and ingest documents into the vector database."""
        print("Loading documents...")
        documents = self.document_processor.load_documents(file_paths)

        print("Chunking documents...")
        chunks = self.document_processor.chunk_documents(documents)

        print("Adding to vector database...")
        self.vector_store.add_documents(chunks)

        print(f"Successfully ingested {len(chunks)} chunks from {len(file_paths)} documents")

    def generate_response(self, query: str, context: str) -> str:
        """Generate response using Ollama with retrieved context."""
        prompt = f"""
        You are a helpful assistant that answers questions based on the provided context.
        Use the context to answer the question accurately and concisely.

        Context:
        {context}

        Question: {query}

        Answer:
        """

        response = ollama.generate(
            model=self.model_name,
            prompt=prompt,
            options={
                'temperature': 0.7,
                'top_p': 0.9,
                'max_tokens': 500
            }
        )

        return response['response']

    def query(self, question: str, n_results: int = 5) -> Dict:
        """Main query method that performs retrieval and generation."""
        # Retrieve relevant documents
        search_results = self.vector_store.similarity_search(question, n_results)

        # Combine retrieved documents as context
        context = "\n\n".join(search_results['documents'])

        # Generate response
        response = self.generate_response(question, context)

        return {
            'question': question,
            'answer': response,
            'sources': search_results['metadatas'],
            'confidence_scores': search_results['distances']
        }
    
from rank_bm25 import BM25Okapi
import numpy as np

class HybridRAG(RAGApplication):
    def __init__(self, model_name: str = "llama3.2:3b"):
        super().__init__(model_name)
        self.bm25_index = None
        self.documents = []

    def build_bm25_index(self, documents: List[str]):
        """Build BM25 index for keyword-based search."""
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25_index = BM25Okapi(tokenized_docs)
        self.documents = documents

    def hybrid_search(self, query: str, n_results: int = 5, alpha: float = 0.7):
        """Combine semantic and keyword search for better retrieval."""
        # Semantic search
        semantic_results = self.vector_store.similarity_search(query, n_results * 2)

        # Keyword search
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25_index.get_scores(tokenized_query)

        # Combine scores (alpha controls semantic vs keyword balance)
        combined_scores = []
        for i, doc in enumerate(semantic_results['documents']):
            semantic_score = 1 - semantic_results['distances'][i]  # Convert distance to similarity
            keyword_score = bm25_scores[i] if i < len(bm25_scores) else 0

            combined_score = alpha * semantic_score + (1 - alpha) * keyword_score
            combined_scores.append((combined_score, i))

        # Sort by combined score and return top results
        combined_scores.sort(reverse=True)
        top_indices = [idx for _, idx in combined_scores[:n_results]]

        return {
            'documents': [semantic_results['documents'][i] for i in top_indices],
            'metadatas': [semantic_results['metadatas'][i] for i in top_indices],
            'distances': [semantic_results['distances'][i] for i in top_indices]
        }
    
class AdvancedRAG(HybridRAG):
    def expand_query(self, original_query: str) -> List[str]:
        """Generate related queries to improve retrieval coverage."""
        expansion_prompt = f"""
        Generate 3 related questions or alternative phrasings for the following query.
        Focus on different aspects and synonyms that might help find relevant information.

        Original query: {original_query}

        Related queries (one per line):
        """

        response = ollama.generate(
            model=self.model_name,
            prompt=expansion_prompt,
            options={'temperature': 0.8}
        )

        expanded_queries = [line.strip() for line in response['response'].split('\n') if line.strip()]
        return [original_query] + expanded_queries[:3]

    def rerank_results(self, query: str, documents: List[str]) -> List[int]:
        """Rerank retrieved documents based on relevance to the query."""
        scores = []

        for doc in documents:
            relevance_prompt = f"""
            Rate the relevance of this document to the query on a scale of 1-10.
            Only respond with a number.

            Query: {query}
            Document: {doc[:500]}...

            Relevance score:
            """

            response = ollama.generate(
                model=self.model_name,
                prompt=relevance_prompt,
                options={'temperature': 0.1}
            )

            try:
                score = float(response['response'].strip())
                scores.append(score)
            except:
                scores.append(5.0)  # Default score

        # Return indices sorted by relevance score
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    
from functools import lru_cache
import pickle
import hashlib

class OptimizedRAG(AdvancedRAG):
    def __init__(self, model_name: str = "llama3.2:3b", cache_size: int = 100):
        super().__init__(model_name)
        self.response_cache = {}
        self.cache_size = cache_size

    def _cache_key(self, query: str) -> str:
        """Generate cache key for query."""
        return hashlib.md5(query.encode()).hexdigest()

    @lru_cache(maxsize=100)
    def cached_embedding(self, text: str):
        """Cache embeddings to reduce computation."""
        return self.vector_store.embedding_model.encode([text])[0]

    def query_with_cache(self, question: str) -> Dict:
        """Query with response caching."""
        cache_key = self._cache_key(question)

        if cache_key in self.response_cache:
            print("Cache hit!")
            return self.response_cache[cache_key]

        result = self.query(question)

        # Manage cache size
        if len(self.response_cache) >= self.cache_size:
            # Remove oldest entry
            oldest_key = next(iter(self.response_cache))
            del self.response_cache[oldest_key]

        self.response_cache[cache_key] = result
        return result
    
import asyncio
import aiofiles
from concurrent.futures import ThreadPoolExecutor

class AsyncRAG(OptimizedRAG):
    def __init__(self, model_name: str = "llama3.2:3b", max_workers: int = 4):
        super().__init__(model_name)
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    async def async_generate_response(self, query: str, context: str) -> str:
        """Asynchronous response generation."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor,
            self.generate_response,
            query,
            context
        )

    async def batch_query(self, questions: List[str]) -> List[Dict]:
        """Process multiple queries concurrently."""
        tasks = [self.query_with_cache(q) for q in questions]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return results
    
def optimize_ollama_performance():
    """Configuration tips for optimal Ollama performance."""

    # GPU Configuration
    os.environ['OLLAMA_GPU_OVERHEAD'] = '0'
    os.environ['OLLAMA_NUM_PARALLEL'] = '4'

    # Memory optimization
    generation_options = {
        'num_ctx': 2048,        # Context window size
        'num_batch': 512,       # Batch size for prompt processing
        'num_gpu': 1,           # Number of GPU layers
        'temperature': 0.7,     # Response creativity
        'top_p': 0.9,          # Nucleus sampling
        'repeat_penalty': 1.1   # Reduce repetition
    }

    return generation_options

def main():
    # Initialize RAG application
    rag_app = OptimizedRAG(model_name="llama3.2:3b")

    # Ingest documents
    document_paths = [
        # "docs/Quijote.txt",
        "docs/Hamlet.txt"
    ]

    try:
        rag_app.ingest_documents(document_paths)
    except FileNotFoundError:
        print("Sample documents not found. Creating example content...")
        # Create sample documents for demonstration
        sample_docs = {
            "sample_doc1.txt": "This is a sample technical document about RAG applications...",
            "sample_doc2.txt": "Python is a versatile programming language used for AI applications..."
        }

        for filename, content in sample_docs.items():
            with open(filename, 'w') as f:
                f.write(content)

        rag_app.ingest_documents(list(sample_docs.keys()))

    # Interactive query loop
    print("\nRAG Application Ready! Type 'quit' to exit.")
    while True:
        query = input("\nEnter your question: ")
        if query.lower() == 'quit':
            break

        result = rag_app.query_with_cache(query)

        print(f"\nAnswer: {result['answer']}")
        print(f"Sources: {[meta['filename'] for meta in result['sources']]}")
        print(f"Confidence: {1 - min(result['confidence_scores']):.2f}")

if __name__ == "__main__":
    main()