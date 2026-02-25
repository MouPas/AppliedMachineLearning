"""
Assignment 10 - Task 1: Semantic Recipe Retrieval

RecipeRetriever class that:
- Loads FAISS indices from Assignment 8
- Performs semantic search
- Retrieves full metadata from SQLite
- Formats recipes as context
"""

import faiss
import pickle
import sqlite3
import torch
from sentence_transformers import SentenceTransformer

class RecipeRetriever:
    
    def __init__(self, index_path, metadata_path, db_path, model_name='all-MiniLM-L6-v2'):
        """
        Initialize retriever with existing indices from Assignment 8
        
        Args:
            index_path: Path to FAISS index (.faiss)
            metadata_path: Path to metadata (.pkl)
            db_path: Path to SQLite database
            model_name: Sentence-BERT model name
        """
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.recipe_ids = metadata['recipe_ids']
        
        # Load model
        self.model = SentenceTransformer(model_name)
        self.model.eval()
        
        # Database connection
        self.db_path = db_path
    
    def search(self, query, k=3):
        """
        Semantic search for recipes
        
        Args:
            query: Natural language query
            k: Number of results
        
        Returns:
            List of (recipe_id, distance) tuples
        """
        # Encode query
        with torch.no_grad():
            query_embedding = self.model.encode(query, convert_to_numpy=True)
        
        # Search FAISS
        query_vec = query_embedding.reshape(1, -1).astype('float32')
        distances, indices = self.index.search(query_vec, k)
        
        # Map to recipe IDs
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            recipe_id = self.recipe_ids[idx]
            results.append((recipe_id, float(dist)))
        
        return results
    
    def get_recipe(self, recipe_id):
        """
        Retrieve full recipe from database
    
        Args:
        recipe_id: Recipe ID
    
        Returns:
        Dictionary with recipe metadata
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
    
    # FIX: Use "Unnamed: 0" instead of "id"
        cursor.execute('SELECT * FROM recipes WHERE "Unnamed: 0" = ?', (recipe_id,))
        row = cursor.fetchone()
    
        if not row:
            conn.close()
            return None
    
    # Get column names
        columns = [desc[0] for desc in cursor.description]
        conn.close()
    
    # Map to dict
        recipe = dict(zip(columns, row))
        return recipe
    
    def retrieve(self, query, k=3):
        """
        Full retrieval: search + get metadata
        
        Args:
            query: Natural language query
            k: Number of results
        
        Returns:
            List of recipe dictionaries with distances
        """
        # Search
        search_results = self.search(query, k)
        
        # Get full recipes
        recipes = []
        for recipe_id, distance in search_results:
            recipe = self.get_recipe(recipe_id)
            if recipe:
                recipe['distance'] = distance
                recipes.append(recipe)
        
        return recipes
    
    def format_context(self, recipes):
        """
        Format recipes as context for LLM
        
        Args:
            recipes: List of recipe dictionaries
        
        Returns:
            Formatted context string
        """
        context = ""
        
        for i, recipe in enumerate(recipes, 1):
            context += f"Recipe {i}: {recipe['title']}\n"
            context += f"Ingredients: {recipe['ingredients']}\n"
            context += f"Instructions: {recipe['directions']}\n"
            context += f"Source: {recipe.get('source', 'N/A')}\n\n"
        
        return context

# ─────────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Paths from Assignment 8
    index_path = 'data/indices/title.faiss'
    metadata_path = 'data/indices/title_meta.pkl'
    db_path = 'data/recipes.db'
    
    # Initialize
    retriever = RecipeRetriever(index_path, metadata_path, db_path)
    
    # Test query
    query = "chocolate cake recipe"
    recipes = retriever.retrieve(query, k=3)
    
    print(f"Query: '{query}'")
    print(f"Found {len(recipes)} recipes:\n")
    
    for recipe in recipes:
        print(f"- {recipe['title']}")
        print(f"  Distance: {recipe['distance']:.4f}")
        print()
    
    # Format as context
    context = retriever.format_context(recipes)
    print("Context for LLM:")
    print(context[:300] + "...")

