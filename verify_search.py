"""
Quick test script to verify the search functionality is working correctly.

WHAT IT DOES:
- Runs sample queries against the VectorStore
- Shows which ads match for different types of queries
- Helps you understand how the hybrid search (BM25 + embeddings) behaves

USE THIS WHEN:
- Testing if search is working after initial setup
- Experimenting with different query types to see what matches
- Debugging search quality (are the right ads being returned?)
- Understanding the difference between semantic and keyword matching

USAGE:
    python verify_search.py

NOTE: This is different from debug_db.py:
- debug_db.py = inspects the database contents and structure
- verify_search.py = tests actual search queries and results
"""

from adlocal.pipeline.embed import VectorStore

def test():
    print("Initializing VectorStore...")
    store = VectorStore()
    
    # Test queries
    queries = [
        "I want to eat some tacos",
        "I need to do my taxes",
        "I want to buy a new car",
        "Something completely random and unrelated to ads"
    ]
    
    count = store.collection.count()
    print(f"Collection count: {count}")
    
    if count == 0:
        print("Error: Collection is empty! Did the pipeline run?")
        return
    
    for q in queries:
        print(f"\nQuery: '{q}'")
        matches = store.search(q, n_results=3)
        for m in matches:
            print(f"  Match: {m['metadata']['filename']}")
            print(f"  Distance: {m['distance']:.4f}")

if __name__ == "__main__":
    test()
