import faiss
import pickle
import sqlite3
import torch
import gc
from sentence_transformers import SentenceTransformer


class RecipeRetriever:
    """
    Retrieves recipes using semantic search with Sentence-BERT.
    
    Uses FAISS index with cosine similarity to find relevant recipes.
    SQLite database stores full recipe metadata.
    """
    
    def __init__(self, faiss_index_path, metadata_path, database_path, model_name='all-MiniLM-L6-v2'):
        # Load FAISS index (recipe embeddings)
        self.index = faiss.read_index(faiss_index_path)
        
        # Load metadata (recipe IDs)
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.recipe_ids = metadata['recipe_ids']
        
        # Model config
        self.model_name = model_name
        self.model = None  # Lazy loading: Only load when needed
        self.database_path = database_path
    
    def load_model(self):
        """Load Sentence-BERT model. Only called when needed."""
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
            self.model.eval()
    
    def unload_model(self):
        """Free model from memory. Important for RAM management."""
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
    
    def search(self, query_text, top_k=3):
        """
        Search for recipes by query text.
        
        Returns list of (recipe_id, distance) tuples.
        Lower distance = more similar (cosine similarity).
        """
        self.load_model()
        
        # Encode query to embedding using Sentence-BERT
        with torch.no_grad():
            query_embedding = self.model.encode(query_text, convert_to_numpy=True)
        
        # Prepare for FAISS search
        query_vector = query_embedding.reshape(1, -1).astype('float32')
        
        # CRITICAL: Normalize for cosine similarity
        # Must match preprocessing where embeddings were normalized
        faiss.normalize_L2(query_vector)
        
        # Search in FAISS index
        distances, indices = self.index.search(query_vector, top_k)
        
        # Build results
        results = []
        for index, distance in zip(indices[0], distances[0]):
            recipe_id = self.recipe_ids[index]
            results.append((recipe_id, float(distance)))
        
        return results
    
    def get_recipe_from_database(self, recipe_id):
        """Fetch full recipe data from SQLite database."""
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM recipes WHERE "Unnamed: 0" = ?', (recipe_id,))
        row = cursor.fetchone()
        
        if not row:
            conn.close()
            return None
        
        # Build dict from row
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        
        recipe_dict = dict(zip(columns, row))
        return recipe_dict
    
    def retrieve(self, query_text, top_k=3):
        """
        Complete retrieval: Search + fetch full recipe data.
        
        Returns list of recipe dicts with 'distance' added.
        """
        search_results = self.search(query_text, top_k)
        
        recipes = []
        for recipe_id, distance in search_results:
            recipe = self.get_recipe_from_database(recipe_id)
            if recipe:
                recipe['distance'] = distance
                recipes.append(recipe)
        
        return recipes
    
    def format_context_for_llm(self, recipes):
        """
        Format retrieved recipes as context string for LLM.
        
        Parses JSON-encoded ingredients and directions into readable format.
        Ingredients and directions are displayed line by line.
        """
        context = ""
        
        for i, recipe in enumerate(recipes, 1):
            title = recipe.get('title', 'Unknown')
            
            # Parse ingredients from JSON string to list
            ingredients = self._parse_json_field(recipe.get('ingredients', ''))
            directions = self._parse_json_field(recipe.get('directions', ''))
            
            context += f"Recipe {i}: {title}\n\n"
            
            context += "Ingredients:\n"
            for ing in ingredients:
                context += f"- {ing}\n"
            
            context += "\nDirections:\n"
            for step_num, direction in enumerate(directions, 1):
                context += f"{step_num}. {direction}\n"
            
            context += "\n"
        
        return context
    
    def _parse_json_field(self, field):
        """
        Parse a JSON-encoded list field from the database.
        
        Recipe fields like ingredients and directions are stored as 
        JSON strings: '["item1", "item2", ...]'
        
        Returns:
            list of strings
        """
        import json
        
        if not field:
            return []
        
        field_str = str(field)
        
        try:
            parsed = json.loads(field_str)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except (json.JSONDecodeError, TypeError):
            pass
        
        # Fallback: return as single item
        return [field_str]
    
    def get_direction_steps(self, recipe):
        """
        Extract individual direction steps from a recipe.
        
        Used by app.py for per-step video retrieval.
        Each direction step becomes a separate CLIP query.
        
        Returns:
            list of dicts: [{"step_number": 1, "text": "Preheat oven..."}, ...]
        """
        directions = self._parse_json_field(recipe.get('directions', ''))
        
        steps = []
        for i, direction in enumerate(directions, 1):
            if direction.strip():
                steps.append({
                    "step_number": i,
                    "text": direction.strip()
                })
        
        return steps