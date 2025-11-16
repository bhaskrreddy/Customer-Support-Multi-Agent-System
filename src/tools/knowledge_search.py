"""Knowledge Base Search with FAISS"""
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pathlib import Path
import pickle
import os

class KnowledgeBase:
    def __init__(self, config):
        self.config = config
        kb_path = config.get_path("knowledge_base")
        self.index_path = Path(config.get("vector_db.persist_directory")) / "faiss.index"
        self.data_path = Path(config.get("vector_db.persist_directory")) / "kb_data.pkl"
        
        # Initialize embedding model
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load or create index
        if self.index_path.exists() and self.data_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.data_path, 'rb') as f:
                self.articles = pickle.load(f)
        else:
            self._create_index(kb_path)
    
    def _create_index(self, kb_path):
        # Load KB articles
        with open(kb_path) as f:
            self.articles = json.load(f)
        
        # Create embeddings
        texts = [a['content'] for a in self.articles]
        embeddings = self.encoder.encode(texts)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        # Save index
        os.makedirs(self.index_path.parent, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with open(self.data_path, 'wb') as f:
            pickle.dump(self.articles, f)
    
    def search(self, query, category=None, top_k=2):
        # Encode query
        query_vec = self.encoder.encode([query]).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_vec, top_k)
        
        results = []
        for idx in indices[0]:
            if idx < len(self.articles):
                article = self.articles[idx]
                if category is None or article['category'] == category:
                    results.append({
                        'title': article['title'],
                        'content': article['content']
                    })
        
        return results[:top_k]
    
    def get_context(self, query, category=None):
        articles = self.search(query, category)
        if not articles:
            return ""
        return "\n\nKB Info:\n" + "\n".join([f"- {a['title']}: {a['content']}" for a in articles])