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
    
    def __init__(self, faiss_index_path, metadata_path, database_path, model_name='all-MiniLM-L6-v2'):
        # Load FAISS index and metadata for recipe retrieval
        self.index = faiss.read_index(faiss_index_path)
        
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.recipe_ids = metadata['recipe_ids']
        
        self.model_name = model_name
        self.model = None
        self.database_path = database_path
    
    def load_model(self):
        # Lazy load Sentence-BERT model for encoding queries
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
            self.model.eval()
    
    def unload_model(self):
        # Free model from memory
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
    
    def search(self, query_text, top_k=3):
        # Encode query and search FAISS index for similar recipes
        self.load_model()
        
        with torch.no_grad():
            query_embedding = self.model.encode(query_text, convert_to_numpy=True)
        
        query_vector = query_embedding.reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_vector)
        
        distances, indices = self.index.search(query_vector, k=top_k)
        
        results = []
        for index, distance in zip(indices[0], distances[0]):
            recipe_id = self.recipe_ids[index]
            results.append((recipe_id, float(distance)))
        
        return results
    
    def get_recipe_from_database(self, recipe_id):
        # Fetch full recipe data from SQLite database
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM recipes WHERE "Unnamed: 0" = ?', (recipe_id,))
        row = cursor.fetchone()
        
        if not row:
            conn.close()
            return None
        
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        
        return dict(zip(columns, row))
    
    def retrieve(self, query_text, top_k=3):
        # Search and fetch full recipe data
        search_results = self.search(query_text, top_k)
        
        recipes = []
        for recipe_id, distance in search_results:
            recipe = self.get_recipe_from_database(recipe_id)
            if recipe:
                recipe['distance'] = distance
                recipes.append(recipe)
        
        return recipes
    
    def format_context_for_llm(self, recipes):
        # Format retrieved recipes as context string for LLM
        context = ""
        
        for i, recipe in enumerate(recipes, 1):
            title = recipe.get('title', 'Unknown')
            ingredients = str(recipe.get('ingredients', ''))[:200]
            directions = str(recipe.get('directions', ''))[:200]
            
            context += f"Recipe {i}: {title}\n"
            context += f"Ingredients: {ingredients}...\n"
            context += f"Instructions: {directions}...\n\n"
        
        return context


class VideoRetriever:
    
    def __init__(self, faiss_index_path, metadata_path, model_name='openai/clip-vit-base-patch32'):
        # Load FAISS index and metadata for video clip retrieval
        self.index = faiss.read_index(faiss_index_path)
        
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.video_metadata = metadata['metadata']
        
        self.model_name = model_name
        self.clip_model = None
        self.clip_processor = None
    
    def load_model(self):
        # Lazy load CLIP model for text-video matching
        if self.clip_model is None:
            self.clip_model = CLIPModel.from_pretrained(self.model_name)
            self.clip_processor = CLIPProcessor.from_pretrained(self.model_name)
            self.clip_model.eval()
    
    def unload_model(self):
        # Free CLIP model from memory
        if self.clip_model is not None:
            del self.clip_model
            del self.clip_processor
            self.clip_model = None
            self.clip_processor = None
            gc.collect()
    
    def search(self, query_text, top_k=3):
        # Encode text query with CLIP and search video index
        self.load_model()
        
        query_short = query_text[:200]
        
        inputs = self.clip_processor(
            text=query_short, 
            return_tensors="pt", 
            padding=True,
            truncation=True,
            max_length=77
        )
        
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            query_embedding = text_features.cpu().numpy()
        
        query_vector = query_embedding.reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_vector)
        
        distances, indices = self.index.search(query_vector, k=top_k)
        
        results = []
        for index, distance in zip(indices[0], distances[0]):
            results.append((int(index), float(distance)))
        
        return results
    
    def retrieve(self, query_text, top_k=3):
        # Search and fetch video metadata
        search_results = self.search(query_text, top_k)
        
        videos = []
        for video_index, distance in search_results:
            if video_index < len(self.video_metadata):
                metadata = self.video_metadata[video_index].copy()
                metadata['distance'] = distance
                videos.append(metadata)
        
        return videos
    
    def match_steps_to_video(self, recipe_id, recipe_directions):
        # Match recipe steps to video timestamps using CLIP embeddings
        if not recipe_directions or not recipe_directions.strip():
            return pd.DataFrame()
        
        steps = [s.strip() for s in recipe_directions.split('\n') if s.strip()]
        if not steps:
            return pd.DataFrame()
        
        self.load_model()
        matched_steps = []
        
        for step_idx, step_text in enumerate(steps):
            inputs = self.clip_processor(
                text=step_text, 
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            )
            
            with torch.no_grad():
                text_features = self.clip_model.get_text_features(**inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                step_embedding = text_features.cpu().numpy()
            
            step_vector = step_embedding.reshape(1, -1).astype('float32')
            faiss.normalize_L2(step_vector)
            
            distances, indices = self.index.search(step_vector, k=20)
            
            for idx, distance in zip(indices[0], distances[0]):
                if idx >= len(self.video_metadata):
                    continue
                    
                metadata = self.video_metadata[idx]
                
                if str(metadata.get('recipe_id', '')) == str(recipe_id):
                    instruction_short = step_text[:50] + '...' if len(step_text) > 50 else step_text
                    
                    matched_steps.append({
                        'Step': step_idx + 1,
                        'Instruction': instruction_short,
                        'Time': f"{metadata['start_time']:.1f}s",
                        'Similarity': f"{distance:.3f}",
                        'video_path': metadata['video_path'],
                        'timestamp': metadata['start_time']
                    })
                    break
        
        return pd.DataFrame(matched_steps)


class RAGChatbot:
    
    def __init__(self, llm_model_name):
        # Initialize chatbot with TinyLlama model
        self.llm_model_name = llm_model_name
        self.llm_model = None
        self.llm_tokenizer = None
        
        self.system_prompt = """You are a helpful cooking assistant.
Use the provided recipes as context to answer the user's question.
Be concise and practical."""
    
    def load_llm(self):
        # Lazy load LLM model and tokenizer
        if self.llm_model is None:
            self.llm_tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                self.llm_model_name,
                torch_dtype=torch.float32
            )
            self.llm_model.eval()
    
    def unload_llm(self):
        # Free LLM from memory
        if self.llm_model is not None:
            del self.llm_model
            del self.llm_tokenizer
            self.llm_model = None
            self.llm_tokenizer = None
            gc.collect()
    
    def count_tokens(self, text):
        # Count tokens for context window tracking
        self.load_llm()
        tokens = self.llm_tokenizer.encode(text)
        return len(tokens)
    
    def build_prompt(self, user_query, recipe_context, conversation_history):
        # Build complete prompt in TinyLlama chat format
        prompt = f"<|system|>\n{self.system_prompt}\n</|system|>\n\n"
        prompt += f"<|context|>\n{recipe_context}\n</|context|>\n\n"
        
        for message in conversation_history:
            role = message["role"]
            content = message["content"]
            prompt += f"<|{role}|>\n{content}\n</|{role}|>\n\n"
        
        prompt += f"<|user|>\n{user_query}\n</|user|>\n\n"
        prompt += "<|assistant|>\n"
        
        return prompt
    
    def generate(self, prompt, max_new_tokens=400):
        # Generate response using TinyLlama
        self.load_llm()
        
        inputs = self.llm_tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"]
        
        with torch.no_grad():
            outputs = self.llm_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True,
                repetition_penalty=1.2,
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


recipe_retriever = None
video_retriever = None
chatbot = None


def initialize_system():
    # Initialize all retrieval and generation components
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


def create_video_html(video_path, start_time=0):
    # Create HTML5 video player with timestamp control and time display
    return f"""
    <div style="width: 100%;">
        <video id="recipeVideo" width="100%" height="400" controls>
            <source src="/file={video_path}" type="video/mp4">
            Your browser does not support the video tag.
        </video>
        <div style="margin-top: 10px; padding: 10px; background-color: #2d2d2d; border-radius: 5px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span id="currentTime" style="font-size: 16px; color: #ffffff;">0:00</span>
                <span style="font-size: 14px; color: #888888;">/</span>
                <span id="duration" style="font-size: 16px; color: #ffffff;">0:00</span>
            </div>
            <div style="margin-top: 5px; font-size: 12px; color: #888888;" id="jumpInfo">
                Jumped to: {start_time:.1f}s
            </div>
        </div>
    </div>
    <script>
        var video = document.getElementById('recipeVideo');
        var currentTimeDisplay = document.getElementById('currentTime');
        var durationDisplay = document.getElementById('duration');
        var jumpInfo = document.getElementById('jumpInfo');
        
        function formatTime(seconds) {{
            var mins = Math.floor(seconds / 60);
            var secs = Math.floor(seconds % 60);
            return mins + ':' + (secs < 10 ? '0' : '') + secs;
        }}
        
        video.currentTime = {start_time};
        video.play();
        
        video.addEventListener('loadedmetadata', function() {{
            durationDisplay.textContent = formatTime(video.duration);
        }});
        
        video.addEventListener('timeupdate', function() {{
            currentTimeDisplay.textContent = formatTime(video.currentTime);
        }});
        
        if ({start_time} > 0) {{
            setTimeout(function() {{
                jumpInfo.style.display = 'none';
            }}, 3000);
        }} else {{
            jumpInfo.style.display = 'none';
        }}
    </script>
    """


def process_user_message(user_message, conversation_history, progress=gr.Progress()):
    # Main RAG pipeline with progress tracking
    progress(0, desc="Initializing models...")
    initialize_system()
    
    progress(0.2, desc="Searching recipes...")
    recipes = recipe_retriever.retrieve(user_message, top_k=3)
    recipe_context = recipe_retriever.format_context_for_llm(recipes)
    
    progress(0.4, desc="Generating response...")
    prompt = chatbot.build_prompt(user_message, recipe_context, conversation_history)
    assistant_response = chatbot.generate(prompt)
    
    progress(0.6, desc="Finding videos...")
    if recipes:
        video_query = f"{user_message} {recipes[0]['title']}"
    else:
        video_query = user_message
    
    videos = video_retriever.retrieve(video_query, top_k=3)
    
    conversation_history.append({"role": "user", "content": user_message})
    conversation_history.append({"role": "assistant", "content": assistant_response})
    
    progress(0.8, desc="Matching steps to video...")
    full_prompt = chatbot.build_prompt("", recipe_context, conversation_history)
    token_count = chatbot.count_tokens(full_prompt)
    token_display = f"Tokens: {token_count}/2048"
    
    video_table_data = []
    for rank, video in enumerate(videos, 1):
        video_table_data.append({
            "Rank": rank,
            "Food": video.get('food_type', 'Unknown'),
            "Similarity": f"{video.get('distance', 0):.3f}",
            "Duration": f"{video.get('duration', 0):.1f}s",
            "Path": video.get('video_path', '')
        })
    video_df = pd.DataFrame(video_table_data)
    
    step_navigation_df = pd.DataFrame()
    video_html = "<p>No video selected</p>"
    
    if recipes and videos:
        top_recipe = recipes[0]
        top_video = videos[0]
        
        directions = top_recipe.get('directions', '')
        recipe_id = top_video.get('recipe_id', '')
        
        if directions and recipe_id:
            step_navigation_df = video_retriever.match_steps_to_video(recipe_id, directions)
        
        video_html = create_video_html(top_video['video_path'], 0)
    
    progress(1.0, desc="Done!")
    
    return (
        conversation_history,
        conversation_history,
        recipe_context,
        token_display,
        video_df,
        step_navigation_df,
        video_html
    )


def handle_video_selection(video_df, selection_event: gr.SelectData):
    # Handle click on video playlist to load selected video
    if video_df is None or len(video_df) == 0:
        return "<p>No video</p>"
    
    row_index = selection_event.index[0]
    video_path = video_df.iloc[row_index]['Path']
    
    return create_video_html(video_path, 0)


def handle_step_selection(step_df, selection_event: gr.SelectData):
    # Handle click on recipe step to jump to timestamp in video
    if step_df is None or len(step_df) == 0:
        return "<p>No step</p>"
    
    row_index = selection_event.index[0]
    video_path = step_df.iloc[row_index]['video_path']
    timestamp = step_df.iloc[row_index]['timestamp']
    
    return create_video_html(video_path, timestamp)


with gr.Blocks(title="Cooking Assistant") as demo:
    
    conversation_history_state = gr.State([])
    
    gr.Markdown("# Cooking Assistant with Step Navigation")
    gr.Markdown("Ask about recipes - CLIP finds the exact moment for each step")
    
    with gr.Row():
        
        with gr.Column(scale=1):
            chatbot_display = gr.Chatbot(height=400, label="Chat")
            
            with gr.Row():
                user_input_box = gr.Textbox(
                    placeholder="How do I make carbonara?",
                    show_label=False,
                    scale=4
                )
                send_button = gr.Button("Send", scale=1, variant="primary")
            
            with gr.Accordion("Context & Tokens", open=False):
                context_display = gr.Textbox(
                    label="Retrieved Recipes",
                    lines=6,
                    interactive=False
                )
                token_counter_display = gr.Textbox(
                    label="Token Usage",
                    value="Tokens: 0/2048",
                    interactive=False
                )
        
        with gr.Column(scale=2):
            video_player = gr.HTML(
                label="Video Player",
                value="<p>Send a message to start</p>"
            )
            
            gr.Markdown("### Recipe Steps - Click to jump to timestamp")
            step_navigation_table = gr.Dataframe(
                headers=["Step", "Instruction", "Time", "Similarity"],
                interactive=False,
                height=200
            )
            
            gr.Markdown("### All Videos")
            video_playlist_table = gr.Dataframe(
                headers=["Rank", "Food", "Similarity", "Duration", "Path"],
                interactive=False,
                height=150
            )
    
    send_button.click(
        fn=process_user_message,
        inputs=[user_input_box, conversation_history_state],
        outputs=[
            chatbot_display,
            conversation_history_state,
            context_display,
            token_counter_display,
            video_playlist_table,
            step_navigation_table,
            video_player
        ]
    ).then(
        fn=lambda: "",
        outputs=user_input_box
    )
    
    user_input_box.submit(
        fn=process_user_message,
        inputs=[user_input_box, conversation_history_state],
        outputs=[
            chatbot_display,
            conversation_history_state,
            context_display,
            token_counter_display,
            video_playlist_table,
            step_navigation_table,
            video_player
        ]
    ).then(
        fn=lambda: "",
        outputs=user_input_box
    )
    
    step_navigation_table.select(
        fn=handle_step_selection,
        inputs=[step_navigation_table],
        outputs=[video_player]
    )
    
    video_playlist_table.select(
        fn=handle_video_selection,
        inputs=[video_playlist_table],
        outputs=[video_player]
    )


if __name__ == "__main__":
    print("Starting Cooking Assistant...")
    print("Open http://localhost:7860")
    demo.launch(share=False)