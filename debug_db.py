"""
Debug utility to inspect the VectorStore database and search indexes.

USE THIS WHEN:
- Verifying that ads were processed correctly after adding new videos
- Debugging why certain ads aren't matching (check if they're in the index)
- Inspecting BM25 and ChromaDB contents to ensure embeddings were generated
- Testing search queries to see what results are returned

USAGE:
    python debug_db.py
NOTE: This is different from verify_search.py:
- debug_db.py = inspects the database contents and structure
- verify_search.py = tests actual search queries and results
"""

from src.adlocal.pipeline.embed import VectorStore
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)

def inspect_db():
    print("Initializing VectorStore...")
    vs = VectorStore()
    print(f"\n--- BM25 Index ---")
    print(f"Document count: {len(vs.documents_ids)}")
    if len(vs.documents_ids) > 0:
        print(f"First 5 docs: {vs.documents_ids[:5]}")
    else:
        print("BM25 index is empty!")

    print(f"\n--- ChromaDB ---")
    count = vs.collection.count()
    print(f"Collection count: {count}")
    
    if count > 0:
        print("\nPeeking at first item:")
        peek = vs.collection.peek(limit=1)
        print(f"IDs: {peek['ids']}")
        print(f"Metadatas: {peek['metadatas']}")
    
    print("\n--- Test Search ---")
    query = "I'm really excited for the Kendrick Lamar Super Bowl performance"
    print(f"Query: {query}")
    results = vs.search(query)
    
    if results:
        print(f"Found {len(results)} matches:")
        for res in results:
            meta = res['metadata']
            print(f"- {meta.get('title', 'NO TITLE')} ({meta.get('filename', 'NO FILENAME')})")
            print(f"  Score: {res['score']:.4f} (Dist: {res['distance']:.4f})")
    else:
        print("No matches found.")

if __name__ == "__main__":
    inspect_db()
