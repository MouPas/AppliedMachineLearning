import faiss
import pickle
import sqlite3
import torch
import gc
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel, AutoModelForCausalLM, AutoTokenizer


# RecipeRetriever


class RecipeRetriever:
    
    def __init__(self, index_path, metadata_path, db_path, model_name='all-MiniLM-L6-v2'):
        self.index = faiss.read_index(index_path)
        
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.recipe_ids = metadata['recipe_ids']
        
        self.model_name = model_name
        self.model = None
        self.db_path = db_path
    
    def load_model(self):
        if self.model is None:
            print("  Loading Sentence-BERT...")
            self.model = SentenceTransformer(self.model_name)
            self.model.eval()
    
    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
    
    def search(self, query, k=3):
        self.load_model()
        
        with torch.no_grad():
            query_embedding = self.model.encode(query, convert_to_numpy=True)
        
        query_vec = query_embedding.reshape(1, -1).astype('float32')
        
        # Normalize for cosine similarity (consistent with preprocessing)
        faiss.normalize_L2(query_vec)
        
        distances, indices = self.index.search(query_vec, k)
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            recipe_id = self.recipe_ids[idx]
            results.append((recipe_id, float(dist)))
        
        return results
    
    def get_recipe(self, recipe_id):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM recipes WHERE "Unnamed: 0" = ?', (recipe_id,))
        row = cursor.fetchone()
        
        if not row:
            conn.close()
            return None
        
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        
        recipe = dict(zip(columns, row))
        return recipe
    
    def retrieve(self, query, k=3):
        search_results = self.search(query, k)
        
        recipes = []
        for recipe_id, distance in search_results:
            recipe = self.get_recipe(recipe_id)
            if recipe:
                recipe['distance'] = distance
                recipes.append(recipe)
        
        return recipes
    
    def format_context(self, recipes):
        context = ""
        
        for i, recipe in enumerate(recipes, 1):
            context += f"Recipe {i}: {recipe['title']}\n"
            context += f"Ingredients: {recipe['ingredients']}\n"
            context += f"Instructions: {recipe['directions']}\n\n"
        
        return context

# ─────────────────────────────────────────────────────────────────
# VideoRetriever 
# ─────────────────────────────────────────────────────────────────

class VideoRetriever:
    
    def __init__(self, index_path, metadata_path, model_name='openai/clip-vit-base-patch32'):
        self.index = faiss.read_index(index_path)
        
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.video_metadata = metadata['metadata']
        
        self.model_name = model_name
        self.clip_model = None
        self.clip_processor = None
    
    def load_model(self):
        if self.clip_model is None:
            print("  Loading CLIP...")
            self.clip_model = CLIPModel.from_pretrained(self.model_name)
            self.clip_processor = CLIPProcessor.from_pretrained(self.model_name)
            self.clip_model.eval()
    
    def unload_model(self):
        if self.clip_model is not None:
            del self.clip_model
            del self.clip_processor
            self.clip_model = None
            self.clip_processor = None
            gc.collect()
    
    def search(self, query, k=3):
        self.load_model()
        
        # Simplified truncation
        query_text = query[:200] if len(query) > 200 else query
        
        inputs = self.clip_processor(
            text=query_text, 
            return_tensors="pt", 
            padding=True,
            truncation=True,      # Truncate if still too long
            max_length=77         # CLIP max tokens
        )
        
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            query_embedding = text_features.cpu().numpy()
        
        query_vec = query_embedding.reshape(1, -1).astype('float32')
        
        # Normalize for cosine similarity (consistent with preprocessing)
        faiss.normalize_L2(query_vec)
        
        distances, indices = self.index.search(query_vec, k)
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append((int(idx), float(dist)))
        
        return results
    
    def retrieve(self, query, k=3):
        search_results = self.search(query, k)
        
        videos = []
        for video_idx, distance in search_results:
            if video_idx < len(self.video_metadata):
                meta = self.video_metadata[video_idx].copy()
                meta['distance'] = distance
                videos.append(meta)
        
        return videos

# ─────────────────────────────────────────────────────────────────
# RAGPipeline (FIXED)
# ─────────────────────────────────────────────────────────────────

class RAGPipeline:
    
    def __init__(self, recipe_retriever, video_retriever, llm_model_name):
        self.recipe_retriever = recipe_retriever
        self.video_retriever = video_retriever
        self.llm_model_name = llm_model_name
        self.llm_model = None
        self.llm_tokenizer = None
        
        self.system_prompt = """You are a helpful cooking assistant.
Use the provided recipes as context to answer the user's question.
Be concise and practical."""
    
    def load_llm(self):
        if self.llm_model is None:
            print("  Loading LLM (TinyLlama)...")
            self.llm_tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                self.llm_model_name,
                torch_dtype=torch.float32,
                device_map="cpu"
            )
            self.llm_model.eval()
            
    
    def unload_llm(self):
        if self.llm_model is not None:
            del self.llm_model
            del self.llm_tokenizer
            self.llm_model = None
            self.llm_tokenizer = None
            gc.collect()
    
    def build_prompt(self, query, context):
        prompt = f"<|system|>\n{self.system_prompt}\n</|system|>\n\n"
        prompt += f"<|context|>\n{context}\n</|context|>\n\n"
        prompt += f"<|user|>\n{query}\n</|user|>\n\n"
        prompt += "<|assistant|>\n"
        
        return prompt
    
    def generate(self, prompt, max_new_tokens=200):
        self.load_llm()
        
        inputs = self.llm_tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"]
        
        print("  Generating response...")
        with torch.no_grad():
            outputs = self.llm_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.llm_tokenizer.eos_token_id,
                eos_token_id=self.llm_tokenizer.eos_token_id
            )
        
        generated_text = self.llm_tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        if "<|assistant|>" in generated_text:
            response = generated_text.split("<|assistant|>")[-1]
        else:
            response = generated_text
        
        response = response.replace("</|assistant|>", "")
        response = response.replace("<|user|>", "")
        response = response.strip()
        
        return response
    
    def run(self, query, k_recipes=3, k_videos=2):
        print(f"\nQuery: '{query}'")
        print("=" * 70)
        
        # Step 1: Retrieve recipes
        print("\n[1/3] Retrieving recipes...")
        recipes = self.recipe_retriever.retrieve(query, k=k_recipes)
        print(f"  Found {len(recipes)} recipes:")
        for recipe in recipes:
            print(f"    - {recipe['title']} (distance: {recipe['distance']:.4f})")
        
        # Unload recipe model
        self.recipe_retriever.unload_model()
        
        # Step 2: Generate response
        print("\n[2/3] Generating response...")
        context = self.recipe_retriever.format_context(recipes)
        prompt = self.build_prompt(query, context)
        response = self.generate(prompt)
        
        
        # Unload LLM
        self.unload_llm()
        
        # Step 3: Retrieve videos 
        print("\n[3/3] Retrieving videos...")
        
        # Build video search query from original query + top recipe title
        if recipes:
            video_query = f"{query} {recipes[0]['title']}"
        else:
            video_query = query
        
        print(f"  Video search query: '{video_query[:50]}...'")
        videos = self.video_retriever.retrieve(video_query, k=k_videos)
        print(f"  Found {len(videos)} videos:")
        for video in videos:
            print(f"    - {video['food_type']} (distance: {video['distance']:.4f})")
        
        # Unload video model
        self.video_retriever.unload_model()
        
        return {
            'query': query,
            'recipes': recipes,
            'response': response,
            'videos': videos
        }

# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    
    
    
    # Initialize retrievers
    print("nitializing RecipeRetriever")
    recipe_retriever = RecipeRetriever(
        'data/indices/title.faiss',
        'data/indices/title_meta.pkl',
        'data/recipes.db'
    )
    
    
    print("Initializing VideoRetriever")
    video_retriever = VideoRetriever(
        'data/indices/video.faiss',
        'data/indices/video_meta.pkl'
    )
    
   
    pipeline = RAGPipeline(
        recipe_retriever, 
        video_retriever,
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )
    
    
    # Test query
    query = "How do cook indian curry"
    results = pipeline.run(query, k_recipes=3, k_videos=2)
    print(f"\nUser: {results['query']}")
    print(f"\nAssistant: {results['response']}")
    print(f"\nRelevant Videos:")
    for video in results['videos']:
        print(f"  - {video['food_type']} ({video['video_path']})")
    
  