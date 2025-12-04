import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import List, Dict, Any, Optional
import yaml
import json
import requests
import pickle
import numpy as np
from rank_bm25 import BM25Okapi
from ..core.config import Config
from ..core.logger import LoggerMixin

class VectorStore(LoggerMixin):
    def __init__(self):
        self.config = Config()
        self.db_dir = Path(self.config.get("paths.db_dir", "data/db"))
        self.db_dir.mkdir(parents=True, exist_ok=True)
        
        # Ollama configuration for embeddings
        self.ollama_embed_url = "http://localhost:11434/api/embeddings"
        self.ollama_embed_model = "nomic-embed-text:latest"
        
        # Ollama configuration for LLM descriptions
        self.ollama_llm_url = "http://localhost:11434/api/generate"
        self.ollama_llm_model = "llama3.2:3b"
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=str(self.db_dir))
        self.collection = self.client.get_or_create_collection(
            name="ad_transcripts",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Load brand metadata (optional)
        self.brand_metadata = self._load_brand_metadata()
        
        # Load description cache
        self.cache_path = Path("data/brand_descriptions_cache.json")
        self.description_cache = self._load_cache()
        
        # BM25 index
        self.bm25_index_path = Path("data/bm25_index.pkl")
        self.bm25 = None
        self.documents_text = []  # For BM25 corpus
        self.documents_ids = []   # Mapping index -> filename
        self._load_bm25_index()
        
        self.logger.info(f"VectorStore initialized: db_dir={self.db_dir}, ollama_model={self.ollama_embed_model}")

    def _load_brand_metadata(self) -> Dict[str, str]:
        """Load optional brand metadata from YAML file"""
        metadata_path = Path("data/brand_metadata.yaml")
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    metadata = yaml.safe_load(f) or {}
                self.logger.info(f"Loaded brand metadata for {len(metadata)} brands")
                return metadata
            except Exception as e:
                self.logger.warning(f"Could not load brand metadata: {e}")
        return {}

    def _load_cache(self) -> Dict[str, str]:
        """Load cached LLM descriptions"""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, 'r') as f:
                    cache = json.load(f)
                self.logger.info(f"Loaded {len(cache)} cached brand descriptions")
                return cache
            except Exception as e:
                self.logger.warning(f"Could not load cache: {e}")
        return {}

    def _save_cache(self):
        """Save description cache to disk"""
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, 'w') as f:
                json.dump(self.description_cache, f, indent=2)
        except Exception as e:
            self.logger.error(f"Could not save cache: {e}")

    def _load_bm25_index(self):
        """Load BM25 index from disk"""
        if self.bm25_index_path.exists():
            try:
                with open(self.bm25_index_path, 'rb') as f:
                    data = pickle.load(f)
                    self.bm25 = data['bm25']
                    self.documents_text = data['documents_text']
                    self.documents_ids = data['documents_ids']
                self.logger.info(f"Loaded BM25 index with {len(self.documents_ids)} documents")
            except Exception as e:
                self.logger.warning(f"Could not load BM25 index: {e}")

    def _save_bm25_index(self):
        """Save BM25 index to disk"""
        try:
            self.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.bm25_index_path, 'wb') as f:
                pickle.dump({
                    'bm25': self.bm25,
                    'documents_text': self.documents_text,
                    'documents_ids': self.documents_ids
                }, f)
            self.logger.info(f"Saved BM25 index with {len(self.documents_ids)} documents")
        except Exception as e:
            self.logger.error(f"Could not save BM25 index: {e}")

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25"""
        return text.lower().split()

    def _generate_embedding_via_ollama(self, text: str) -> List[float]:
        """Generate embedding using Ollama nomic-embed-text"""
        try:
            response = requests.post(
                self.ollama_embed_url,
                json={
                    "model": self.ollama_embed_model,
                    "prompt": text
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("embedding", [])
            else:
                self.logger.error(f"Ollama embedding failed: {response.status_code}")
                return []
                
        except requests.exceptions.ConnectionError:
            self.logger.error("Ollama not running. Start with: ollama serve")
            return []
        except Exception as e:
            self.logger.error(f"Error generating embedding: {e}", exc_info=True)
            return []

    def _generate_brand_description(self, title: str) -> str:
        """Generate brand description using Ollama LLM"""
        # Check cache first
        if title in self.description_cache:
            self.logger.debug(f"Using cached description for: {title[:40]}")
            return self.description_cache[title]
        
        try:
            prompt = f"In 1-2 sentences, describe what this brand does based on the title: '{title}'. Be specific about their industry and services."
            
            self.logger.info(f"Generating LLM description for: {title}")
            
            response = requests.post(
                self.ollama_llm_url,
                json={
                    "model": self.ollama_llm_model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                description = result.get("response", "").strip()
                
                # Cache the result
                self.description_cache[title] = description
                self._save_cache()
                
                self.logger.info(f"Generated description: {description[:80]}...")
                return description
            else:
                self.logger.warning(f"Ollama request failed: {response.status_code}")
                return ""
                
        except requests.exceptions.ConnectionError:
            self.logger.warning("Ollama not running. Start with: ollama serve")
            return ""
        except Exception as e:
            self.logger.error(f"Error generating description: {e}", exc_info=True)
            return ""

    def _extract_title_from_filename(self, filename: str) -> str:
        """Extract clean title from filename"""
        # Remove file extension
        name = Path(filename).stem
        
        # Remove video ID (pattern: [ID] or (ID) at the end)
        import re
        name = re.sub(r'\s*[\[\(][^\]\)]+[\]\)]$', '', name)
        
        # Replace underscores and multiple spaces
        name = name.replace('_', ' ')
        name = re.sub(r'\s+', ' ', name)
        
        return name.strip()

    def add_transcript(self, transcript: Dict[str, Any]):
        """Add transcript to vector store with title and LLM-generated description"""
        self.logger.debug(f"Adding transcript: {transcript.get('filename', 'unknown')}")
        try:
            filename = transcript['filename']
            text = transcript['text']
            
            # Extract title from filename
            title = self._extract_title_from_filename(filename)
            
            # Generate LLM description (uses cache if available)
            llm_description = self._generate_brand_description(title)
            
            # Fallback to manual metadata if LLM fails
            if not llm_description:
                for brand, description in self.brand_metadata.items():
                    if brand.lower() in title.lower():
                        llm_description = description
                        self.logger.debug(f"Using manual metadata for '{brand}'")
                        break
            
            # Combine: [Title] [LLM Description] [Transcript]
            combined_text = f"{title}. {llm_description} {text}".strip()
            
            self.logger.info(f"Indexing: {title[:50]}...")
            if llm_description:
                self.logger.debug(f"Description: {llm_description[:80]}...")
            
            # Generate embedding via Ollama
            embedding = self._generate_embedding_via_ollama(combined_text)
            
            if not embedding:
                self.logger.error(f"Failed to generate embedding for {filename}")
                return
            
            # Add to ChromaDB
            self.collection.upsert(
                documents=[combined_text],
                embeddings=[embedding],
                metadatas=[{"filename": filename, "title": title}],
                ids=[filename]
            )
            
            # Add to BM25 corpus
            self.documents_text.append(combined_text)
            self.documents_ids.append(filename)
            
            self.logger.info(f"Indexed: {filename}")
            
        except Exception as e:
            self.logger.error(f"Error indexing {transcript.get('filename')}: {e}", exc_info=True)

    def search(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Hybrid search: BM25 + Semantic"""
        self.logger.debug(f"Searching for: '{query[:60]}...'")  
        try:
            # 1. Semantic search via ChromaDB
            semantic_results = self._semantic_search(query, n_results=n_results)
            
            # 2. BM25 keyword search
            bm25_results = self._bm25_search(query, n_results=n_results)
            
            # 3. Combine scores
            combined = self._combine_results(semantic_results, bm25_results)
            
            # Return top result
            return combined[:1] if combined else []
            
        except Exception as e:
            self.logger.error(f"Search error: {e}")
            return []

    def _semantic_search(self, query: str, n_results: int) -> List[Dict[str, Any]]:
        """Semantic vector search using nomic-embed-text"""
        try:
            embedding = self._generate_embedding_via_ollama(query)
            
            if not embedding:
                return []
            
            results = self.collection.query(
                query_embeddings=[embedding],
                n_results=n_results
            )
            
            matches = []
            if results['ids'] and results['ids'][0]:
                for i, id in enumerate(results['ids'][0]):
                    matches.append({
                        "filename": id,
                        "text": results['documents'][0][i],
                        "semantic_distance": results['distances'][0][i] if 'distances' in results else 0,
                        "metadata": results['metadatas'][0][i]
                    })
            
            return matches
            
        except Exception as e:
            self.logger.error(f"Semantic search error: {e}", exc_info=True)
            return []

    def _bm25_search(self, query: str, n_results: int) -> List[Dict[str, Any]]:
        """BM25 keyword search"""
        if self.bm25 is None:
            return []
        
        try:
            tokenized_query = self._tokenize(query)
            scores = self.bm25.get_scores(tokenized_query)
            
            # Get top N indices
            top_indices = np.argsort(scores)[::-1][:n_results]
            
            matches = []
            for idx in top_indices:
                if idx < len(self.documents_ids):
                    matches.append({
                        "filename": self.documents_ids[idx],
                        "bm25_score": float(scores[idx]),
                        "text": self.documents_text[idx]
                    })
            
            return matches
            
        except Exception as e:
            self.logger.error(f"BM25 search error: {e}", exc_info=True)
            return []

    def _combine_results(self, semantic: List[Dict], bm25: List[Dict]) -> List[Dict[str, Any]]:
        """Combine and normalize semantic + BM25 scores"""
        # Create lookup by filename
        bm25_lookup = {r['filename']: r['bm25_score'] for r in bm25}
        semantic_lookup = {r['filename']: r['semantic_distance'] for r in semantic}
        
        # Normalize BM25 scores to [0, 1]
        max_bm25 = max([r['bm25_score'] for r in bm25]) if bm25 else 1.0
        if max_bm25 == 0:
            max_bm25 = 1.0
        
        # Normalize semantic distances to [0, 1] (lower is better, so invert)
        # Cosine distance is typically [0, 2], normalize and invert
        max_semantic = 2.0
        
        # Combine all unique filenames
        all_filenames = set(semantic_lookup.keys()) | set(bm25_lookup.keys())
        
        combined = []
        for filename in all_filenames:
            # Get normalized scores (higher is better for both)
            bm25_norm = bm25_lookup.get(filename, 0) / max_bm25
            semantic_norm = 1.0 - (semantic_lookup.get(filename, 2.0) / max_semantic)
            
            # Hybrid score: 50/50 blend
            hybrid_score = 0.5 * bm25_norm + 0.5 * semantic_norm
            
            # Get metadata
            semantic_match = next((r for r in semantic if r['filename'] == filename), None)
            
            combined.append({
                "filename": filename,
                "distance": 1.0 - hybrid_score,  # Convert back to distance for compatibility
                "hybrid_score": hybrid_score,
                "bm25_score": bm25_norm,
                "semantic_score": semantic_norm,
                "text": semantic_match['text'] if semantic_match else "",
                "metadata": semantic_match['metadata'] if semantic_match else {"filename": filename}
            })
        
        # Sort by hybrid score (descending)
        combined.sort(key=lambda x: x['hybrid_score'], reverse=True)
        
        # Log scores for debugging
        if combined:
            top = combined[0]
            self.logger.debug(f"Top match: {Path(top['filename']).stem[:40]}")
            self.logger.debug(f"  Hybrid: {top['hybrid_score']:.3f} | BM25: {top['bm25_score']:.3f} | Semantic: {top['semantic_score']:.3f}")
        
        return combined

    def process_all(self):
        """Index all transcripts"""
        self.logger.info("Processing all transcripts for indexing...")
        transcript_dir = Path(self.config.get("paths.transcript_dir"))
        files = list(transcript_dir.glob("*.json"))
        self.logger.info(f"Found {len(files)} transcripts")
        
        # Clear existing data
        self.documents_text = []
        self.documents_ids = []
        
        for file in files:
            try:
                data = json.loads(file.read_text())
                self.add_transcript(data)
            except Exception as e:
                self.logger.error(f"Error reading {file.name}: {e}")
        
        # Build BM25 index
        if self.documents_text:
            tokenized_corpus = [self._tokenize(doc) for doc in self.documents_text]
            self.bm25 = BM25Okapi(tokenized_corpus)
            self._save_bm25_index()
            self.logger.info("BM25 index built and saved")
