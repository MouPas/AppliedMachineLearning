import gradio as gr
import faiss
import pickle
import sqlite3
import torch
import gc
import pandas as pd
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel, AutoModelForCausalLM, AutoTokenizer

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
        
        Truncates long fields to keep context manageable.
        """
        context = ""
        
        for i, recipe in enumerate(recipes, 1):
            title = recipe.get('title', 'Unknown')
            ingredients = str(recipe.get('ingredients', ''))[:200]  # Truncate
            directions = str(recipe.get('directions', ''))[:200]    # Truncate
            
            context += f"Recipe {i}: {title}\n"
            context += f"Ingredients: {ingredients}...\n"
            context += f"Instructions: {directions}...\n\n"
        
        return context
    
class VideoRetriever:
    """
    Retrieves video clips using CLIP-based semantic search.
    
    Uses CLIP to embed both videos (at preprocessing) and text queries
    in the same semantic space, enabling text-to-video search.
    """
    
    def __init__(self, faiss_index_path, metadata_path, model_name='openai/clip-vit-base-patch32'):
        # Load FAISS index (video clip embeddings)
        self.index = faiss.read_index(faiss_index_path)
        
        # Load metadata (video paths, food types, timestamps)
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.video_metadata = metadata['metadata']
        
        # Model config
        self.model_name = model_name
        self.clip_model = None      # Lazy loading
        self.clip_processor = None  # Lazy loading
    
    def load_model(self):
        """Load CLIP model. Only called when needed."""
        if self.clip_model is None:
            self.clip_model = CLIPModel.from_pretrained(self.model_name)
            self.clip_processor = CLIPProcessor.from_pretrained(self.model_name)
            self.clip_model.eval()
    
    def unload_model(self):
        """Free CLIP model from memory."""
        if self.clip_model is not None:
            del self.clip_model
            del self.clip_processor
            self.clip_model = None
            self.clip_processor = None
            gc.collect()
    
    def search(self, query_text, top_k=3):
        """
        Search for video clips by query text.
        
        CLIP limitation: Max 77 tokens. Long text is automatically truncated.
        Returns list of (video_index, distance) tuples.
        """
        self.load_model()
        
        # Simple truncation - let CLIP processor handle the rest
        query_short = query_text[:200]  # Max 200 chars as safety
        
        # Encode text with CLIP
        inputs = self.clip_processor(
            text=query_short, 
            return_tensors="pt", 
            padding=True,
            truncation=True,
            max_length=77  # CLIP max tokens
        )
        
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
            # CLIP normalization (built-in)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            query_embedding = text_features.cpu().numpy()
        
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
            results.append((int(index), float(distance)))
        
        return results
    
    def retrieve(self, query_text, top_k=3):
        """
        Complete retrieval: Search + fetch video metadata.
        
        Returns list of video metadata dicts with 'distance' added.
        """
        search_results = self.search(query_text, top_k)
        
        videos = []
        for video_index, distance in search_results:
            if video_index < len(self.video_metadata):
                metadata = self.video_metadata[video_index].copy()
                metadata['distance'] = distance
                videos.append(metadata)
        
        return videos


class RAGChatbot:
    """
    RAG Chatbot using TinyLlama for text generation.
    
    Generates responses based on retrieved recipe context.
    """
    
    def __init__(self, llm_model_name):
        self.llm_model_name = llm_model_name
        self.llm_model = None      # Lazy loading
        self.llm_tokenizer = None  # Lazy loading
        
        self.system_prompt = """You are a helpful cooking assistant.
Use the provided recipes as context to answer the user's question.
Be concise and practical."""
    
    def load_llm(self):
        """Load TinyLlama model. Only called when needed."""
        if self.llm_model is None:
            self.llm_tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                self.llm_model_name,
                dtype=torch.float32,  # Use dtype not torch_dtype (deprecated)
                device_map="cpu"
            )
            self.llm_model.eval()
    
    def unload_llm(self):
        """Free LLM from memory."""
        if self.llm_model is not None:
            del self.llm_model
            del self.llm_tokenizer
            self.llm_model = None
            self.llm_tokenizer = None
            gc.collect()
    
    def count_tokens(self, text):
        """Count tokens in text. Used for context window tracking."""
        self.load_llm()
        tokens = self.llm_tokenizer.encode(text)
        return len(tokens)
    
    def build_prompt(self, user_query, recipe_context, conversation_history):
        """
        Build complete prompt in TinyLlama chat format.
        
        Structure:
        - System prompt (assistant behavior)
        - Context (retrieved recipes)
        - Conversation history (previous messages)
        - Current user query
        """
        prompt = f"<|system|>\n{self.system_prompt}\n</|system|>\n\n"
        prompt += f"<|context|>\n{recipe_context}\n</|context|>\n\n"
        
        # Add conversation history
        for message in conversation_history:
            role = message["role"]
            content = message["content"]
            prompt += f"<|{role}|>\n{content}\n</|{role}|>\n\n"
        
        # Add current user query
        prompt += f"<|user|>\n{user_query}\n</|user|>\n\n"
        prompt += "<|assistant|>\n"
        
        return prompt
    
    def generate(self, prompt, max_new_tokens=400):
        """Generate response using TinyLlama."""
        self.load_llm()
        
        # Tokenize
        inputs = self.llm_tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"]
        
        # Generate
        with torch.no_grad():
            outputs = self.llm_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True,
                repetition_penalty=1.2,  # Reduce repetition
                pad_token_id=self.llm_tokenizer.eos_token_id,
                eos_token_id=self.llm_tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.llm_tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        # Extract assistant response
        if "<|assistant|>" in generated_text:
            response = generated_text.split("<|assistant|>")[-1]
        else:
            response = generated_text
        
        # Clean up
        response = response.replace("</|assistant|>", "")
        response = response.replace("<|user|>", "")
        response = response.strip()
        
        return response




recipe_retriever = None
video_retriever = None
chatbot = None

def initialize_system():
    """
    Initialize all components on first use.
    
    Called automatically when user sends first message.
    """
    global recipe_retriever, video_retriever, chatbot
    
    if recipe_retriever is None:
        recipe_retriever = RecipeRetriever(
            faiss_index_path='data/indices/title.faiss',
            metadata_path='data/indices/title_meta.pkl',
            database_path='data/recipes.db'
        )
    
    if video_retriever is None:
        video_retriever = VideoRetriever(
            faiss_index_path='data/indices/video.faiss',
            metadata_path='data/indices/video_meta.pkl'
        )
    
    if chatbot is None:
        chatbot = RAGChatbot(llm_model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0")


def process_user_message(user_message, conversation_history):
    """
    Main chat processing function called by Gradio.
    
    Complete RAG pipeline:
    1. Retrieve relevant recipes
    2. Generate response using LLM
    3. Retrieve relevant videos based on original query + top recipe title
    4. Update UI
    
    Args:
        user_message: User's text input
        conversation_history: List of {role, content} dicts
        
    Returns:
        Tuple of (chat_display, history_state, context_text, token_text, video_dataframe)
    """
    
    try:
        # Initialize system if first message
        initialize_system()
        
        # Step 1: Retrieve recipes
        recipes = recipe_retriever.retrieve(user_message, top_k=3)
        recipe_context = recipe_retriever.format_context_for_llm(recipes)
        recipe_retriever.unload_model()  # Free RAM
        
        # Step 2: Generate LLM response
        prompt = chatbot.build_prompt(user_message, recipe_context, conversation_history)
        assistant_response = chatbot.generate(prompt)
        chatbot.unload_llm()  # Free RAM
        
        # Step 3: Retrieve videos based on ORIGINAL QUERY + TOP RECIPE
        # This ensures videos match what the user actually asked for
        # rather than generic cooking instructions from the LLM
        if recipes:
            video_query = f"{user_message} {recipes[0]['title']}"
        else:
            video_query = user_message
        
        videos = video_retriever.retrieve(video_query, top_k=3)
        video_retriever.unload_model()  # Free RAM
        
        # Update conversation history
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": assistant_response})
        
        # Calculate token usage
        full_prompt = chatbot.build_prompt("", recipe_context, conversation_history)
        token_count = chatbot.count_tokens(full_prompt)
        token_display_text = f"Total Tokens: {token_count} / 2048"
        
        # Format videos as DataFrame for Gradio table
        video_table_data = []
        for rank, video in enumerate(videos, 1):
            video_table_data.append({
                "Rank": rank,
                "Food Type": video.get('food_type', 'Unknown'),
                "Recipe ID": video.get('recipe_id', 'N/A'),
                "Similarity": f"{video.get('distance', 0):.4f}",
                "Duration": f"{video.get('duration', 0):.1f}s",
                "Path": video.get('video_path', '')
            })
        video_dataframe = pd.DataFrame(video_table_data)
        
        # Return all outputs for Gradio
        # Note: conversation_history returned twice because:
        # - First: Updates chatbot display
        # - Second: Updates state for next message
        return (
            conversation_history,      # Chatbot display
            conversation_history,      # State
            recipe_context,            # Context display
            token_display_text,        # Token counter
            video_dataframe            # Video playlist
        )
        
    except Exception as e:
        # Error handling: Show error in chat
        error_message = f"Error occurred: {str(e)}"
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": f"Sorry, an error occurred: {error_message}"})
        
        return (
            conversation_history,
            conversation_history,
            f"Error: {error_message}",
            "Error",
            pd.DataFrame()
        )


def handle_video_selection(video_dataframe, selection_event: gr.SelectData):
    """
    Handle user clicking on video in playlist.
    
    Returns video path for video player.
    """
    try:
        if video_dataframe is None or len(video_dataframe) == 0:
            return None
        
        # Get selected row index
        row_index = selection_event.index[0]
        
        # Get video path from dataframe
        video_path = video_dataframe.iloc[row_index]['Path']
        
        return video_path
        
    except Exception:
        return None


# Gradio UI Definition
with gr.Blocks(title="Cooking Assistant RAG") as demo:
    
    # State: Conversation history persists across messages
    conversation_history_state = gr.State([])
    
    # Header
    gr.Markdown("# Cooking Assistant with RAG and Video Retrieval")
    gr.Markdown("Ask me about cooking! I'll find recipes, generate answers, and suggest video tutorials.")
    gr.Markdown("*Note: Running on CPU. First message may take 30-60 seconds to load models.*")
    
    # Main layout: Chat on left, Videos on right
    with gr.Row():
        
        # Left column: Chat interface
        with gr.Column(scale=2):
            gr.Markdown("### Chat")
            
            # Chat display (dictionary format for Gradio)
            chatbot_display = gr.Chatbot(height=500)
            
            # Input row
            with gr.Row():
                user_input_box = gr.Textbox(
                    placeholder="Example: How do I make pasta carbonara?",
                    show_label=False,
                    scale=4
                )
                send_button = gr.Button("Send", scale=1, variant="primary")
            
            # System inspection section
            gr.Markdown("### System Inspection")
            
            with gr.Accordion("System Prompt", open=False):
                system_prompt_display = gr.Textbox(
                    value="You are a helpful cooking assistant.\nUse the provided recipes as context to answer the user's question.\nBe concise and practical.",
                    label="Active System Prompt",
                    interactive=False,
                    lines=3
                )
            
            with gr.Accordion("Retrieved Recipe Context", open=True):
                context_display = gr.Textbox(
                    label="Recipes sent to LLM as context",
                    interactive=False,
                    lines=8,
                    value="No context yet. Send a message to start."
                )
            
            token_counter_display = gr.Textbox(
                label="Token Usage",
                value="Total Tokens: 0 / 2048",
                interactive=False
            )
        
        # Right column: Video panel
        with gr.Column(scale=1):
            gr.Markdown("### Video Demonstrations")
            
            # Video player
            video_player = gr.Video(label="Selected Video", height=300)
            
            # Video playlist (clickable table)
            gr.Markdown("**Playlist** (Click row to play)")
            video_playlist_table = gr.Dataframe(
                headers=["Rank", "Food Type", "Recipe ID", "Similarity", "Duration", "Path"],
                interactive=False
            )
    
    # Event: Send button clicked
    send_button.click(
        fn=process_user_message,
        inputs=[user_input_box, conversation_history_state],
        outputs=[
            chatbot_display,
            conversation_history_state,
            context_display,
            token_counter_display,
            video_playlist_table
        ]
    ).then(
        # Clear input box after sending
        fn=lambda: "",
        inputs=None,
        outputs=user_input_box
    )
    
    # Event: Enter key pressed in input box
    user_input_box.submit(
        fn=process_user_message,
        inputs=[user_input_box, conversation_history_state],
        outputs=[
            chatbot_display,
            conversation_history_state,
            context_display,
            token_counter_display,
            video_playlist_table
        ]
    ).then(
        # Clear input box after sending
        fn=lambda: "",
        inputs=None,
        outputs=user_input_box
    )
    
    # Event: Video selected from playlist
    video_playlist_table.select(
        fn=handle_video_selection,
        inputs=[video_playlist_table],
        outputs=[video_player]
    )


if __name__ == "__main__":
    print("Starting Cooking Assistant...")
    print("Open http://localhost:7860 in your browser")
    print("Models will load automatically on first message")
    demo.launch(share=False)