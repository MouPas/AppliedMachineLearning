import gradio as gr
import pandas as pd
import tempfile
import os
import cv2

print("Current working directory:", os.getcwd())
os.chdir("Code/")

print("Changed working directory to:", os.getcwd())


from recipe_retriever import RecipeRetriever
from video_retriever import VideoRetriever
from chatbot import RAGChatbot



# Global instances (initialized lazily on first user message)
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
            faiss_index_path='../data/indices/title.faiss',
            metadata_path='../data/indices/title_meta.pkl',
            database_path='../data/recipes.db'
        )
    
    if video_retriever is None:
        video_retriever = VideoRetriever(
            faiss_index_path='../data/indices/video.faiss',
            metadata_path='../data/indices/video_meta.pkl'
        )
    
    if chatbot is None:
        chatbot = RAGChatbot(llm_model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0")



# Helper: Convert dict-based history to tuple format for gr.Chatbot
def history_to_tuples(history):
    """
    Convert [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    to [(user_msg, bot_msg), ...] for gr.Chatbot display.
    """
    tuples = []
    for i in range(0, len(history) - 1, 2):
        user_msg = history[i]["content"] if history[i]["role"] == "user" else ""
        bot_msg = history[i + 1]["content"] if history[i + 1]["role"] == "assistant" else ""
        tuples.append((user_msg, bot_msg))
    return tuples


# Main processing function
def process_user_message(user_message, conversation_history):
    """
    Main chat processing function called by Gradio.
    
    Implements the full RAG pipeline:
    
    Step 1: Retrieve relevant recipes using Sentence-BERT + FAISS
    Step 2: Generate structured response with numbered instruction steps
    Step 3: Parse instruction steps from LLM output
    Step 4: For EACH instruction step, retrieve top-k video scenes using CLIP
    
  
    """
    
    try:
        # Initialize system if first message
        initialize_system()
        
        #
        # Step 1: Retrieve relevant recipes
        # Uses Sentence-BERT to encode query, FAISS for similarity search
        # 
        recipes = recipe_retriever.retrieve(user_message, top_k=3)
        recipe_context = recipe_retriever.format_context_for_llm(recipes)
        recipe_retriever.unload_model()  # Free RAM
        
        # 
        # Step 2: Generate response using LLM
        # Truncate history first to fit within context window
        # 
        conversation_history = chatbot.truncate_history(conversation_history, recipe_context)
        prompt = chatbot.build_prompt(user_message, recipe_context, conversation_history)
        assistant_response = chatbot.generate(prompt)
        
        chatbot.unload_llm()  # Free RAM before loading CLIP
        
        # ─────────────────────────────────────────────────────────
        # Step 3: Parse instruction steps from LLM response
        #
        # Videos are matched to the steps the user actually sees in chat.
        # parse_steps() tries numbered patterns first, then falls back
        # to line-based and sentence-based splitting.
        # ─────────────────────────────────────────────────────────
        direction_steps = chatbot.parse_steps(assistant_response)
        
        
        video_table_data = []
        top_recipe_title = recipes[0]['title'] if recipes else ""
        
        for step in direction_steps:
            # Build video query: recipe title + direction text (short for CLIP)
            video_query = f"{top_recipe_title} {step['text'][:60]}"
            
            # Retrieve top-1 video for this specific step
            # One video per instruction step (as per architecture diagram)
            step_videos = video_retriever.retrieve(video_query, top_k=1)
            
            for rank, video in enumerate(step_videos, 1):
                # Fix video path: preprocessing saved relative to g11/
                # but app.py runs from g11/Code/, so prepend ../
                raw_path = video.get('video_path', '')
                video_path = f"../{raw_path}" if not raw_path.startswith('..') else raw_path
                
                video_table_data.append({
                    "Step": step['step_number'],
                    "Direction": step['text'][:80],
                    "Food Type": video.get('food_type', 'Unknown'),
                    "Similarity": f"{video.get('distance', 0):.4f}",
                    "Start": f"{video.get('start_time', 0):.1f}",
                    "End": f"{video.get('end_time', 0):.1f}",
                    "Path": video_path
                })
        
        video_retriever.unload_model()  # Free RAM
        
        video_dataframe = pd.DataFrame(video_table_data)
        
        # Update conversation history
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": assistant_response})
        
        # Calculate token usage (lightweight estimation)
        # Avoids reloading TinyLlama just for token counting
        # Approximation: ~1 token per 4 characters (standard for English text)
        full_prompt = chatbot.build_prompt("", recipe_context, conversation_history)
        token_count = len(full_prompt) // 4
        token_display_text = f"Total Tokens: ~{token_count} / 2048"
        
        # Convert history to tuple format for gr.Chatbot display
        # gr.Chatbot default expects [(user_msg, bot_msg), ...]
        chat_tuples = history_to_tuples(conversation_history)
        
        return (
            chat_tuples,               # Chatbot display (tuples)
            conversation_history,      # State (dicts, for prompt building)
            recipe_context,            # Context display
            token_display_text,        # Token counter
            video_dataframe            # Video playlist (per step)
        )
        
    except Exception as e:
        # Error handling: Show error in chat
        error_message = f"Error occurred: {str(e)}"
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": f"Sorry, an error occurred: {error_message}"})
        
        chat_tuples = history_to_tuples(conversation_history)
        
        return (
            chat_tuples,
            conversation_history,
            f"Error: {error_message}",
            "Error",
            pd.DataFrame()
        )


# ─────────────────────────────────────────────────────────────────
# Video clip extraction and selection handler
CLIP_TEMP_DIR = tempfile.mkdtemp(prefix="cooking_clips_")

def extract_video_clip(video_path, start_time, end_time):
    """
    Extract a short clip from a full video using OpenCV.
    
    The clip corresponds to the specific scene that matched
    the recipe instruction step via CLIP retrieval.
    Clips are cached so repeated clicks load instantly.
    
    Args:
        video_path: Path to full video
        start_time: Clip start in seconds
        end_time: Clip end in seconds
        
    Returns:
        Path to extracted clip, or None if extraction fails
    """
    try:
        output_path = os.path.join(
            CLIP_TEMP_DIR, 
            f"clip_{start_time:.0f}_{end_time:.0f}_{os.path.basename(video_path)}"
        )
        
        # Skip if clip already extracted (cache)
        if os.path.exists(output_path):
            return output_path
        
        # Open source video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if fps == 0:
            cap.release()
            return None
        
        # Calculate frame range
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        
        # Setup writer with mp4v codec
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not writer.isOpened():
            cap.release()
            return None
        
        # Seek to start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Write frames from start to end
        for _ in range(end_frame - start_frame):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
        
        cap.release()
        writer.release()
        
        # Verify output exists and has content
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            return output_path
        else:
            return None
        
    except Exception:
        return None


def handle_video_selection(video_dataframe, selection_event: gr.SelectData):
    """
    Handle user clicking on video in playlist.
    
    Task 3 requirements:
    - Load the corresponding video file
    - Seek to a specified timestamp
    - Start playback automatically
    
    Extracts only the relevant clip (start_time to end_time) from the 
    full video, so the user sees just the scene matching the recipe step.
    Falls back to full video with seek info if ffmpeg is unavailable.
   
    """
    try:
        if video_dataframe is None or len(video_dataframe) == 0:
            return None, "No video selected."
        
        # Get selected row index
        row_index = selection_event.index[0]
        row = video_dataframe.iloc[row_index]
        
        # Get video path and metadata
        video_path = row['Path']
        start_time = float(row.get('Start', 0))
        end_time = float(row.get('End', start_time + 5))
        food_type = row.get('Food Type', 'Unknown')
        step_num = row.get('Step', '?')
        direction = row.get('Direction', '')
        
        # Try to extract just the relevant clip
        clip_path = extract_video_clip(video_path, start_time, end_time)
        
        if clip_path:
            # Success: show extracted clip
            info_text = (
                f"▶ **Step {step_num}:** {direction}\n\n"
                f"**Scene:** {food_type} — Clip from **{start_time:.1f}s** to **{end_time:.1f}s**"
            )
            return clip_path, info_text
        else:
            # Fallback: show full video with seek instruction
            info_text = (
                f"▶ **Step {step_num}:** {direction}\n\n"
                f"**Scene:** {food_type} — Seek to **{start_time:.1f}s** "
                f"(clip extraction failed)"
            )
            return video_path, info_text
        
    except Exception:
        return None, "Error loading video."


# ─────────────────────────────────────────────────────────────────
# Gradio UI Definition
# ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="Cooking Assistant RAG") as demo:
    
    # ─────────────────────────────────────────────────────────────
    # State: Conversation history persists across messages 
    # Uses gr.State as required by assignment
    # ─────────────────────────────────────────────────────────────
    conversation_history_state = gr.State([])
    
    # Header
    gr.Markdown("# Cooking Assistant RAG")
            
    # Main layout: Chat on left, Videos on right
    with gr.Row():
        
        # ─────────────────────────────────────────────────────────
        # Left column: Chat interface 
        # ─────────────────────────────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### Chat")
            
            # Task 1: Chat window displaying user and assistant messages
            chatbot_display = gr.Chatbot(height=500)
            
            # Task 1: Text input field + send mechanism (button + Enter)
            with gr.Row():
                user_input_box = gr.Textbox(
                    placeholder="Example: How do I make better pasta than Seezeit Mensa?",
                    show_label=False,
                    scale=4
                )
                send_button = gr.Button("Send", scale=1, variant="primary")
            
            # ─────────────────────────────────────────────────────
            # Task 2: System Inspection (read-only, auto-updated)
            # ─────────────────────────────────────────────────────
            gr.Markdown("### System Inspection")
            
            # Task 2: Display of the active system prompt (read-only)
            with gr.Accordion("System Prompt", open=False):
                system_prompt_display = gr.Textbox(
                    value=chatbot.system_prompt if chatbot else 
                          "You are a helpful cooking assistant.\n"
                          "Use the provided recipes as context to answer the user's question.\n"
                          "Be concise and practical.\n"
                          "Always format cooking instructions as numbered steps. Example:\n"
                          "1. Preheat oven to 350 degrees.\n"
                          "2. Mix flour and sugar in a bowl.\n"
                          "3. Add eggs and stir until smooth.",
                    label="Active System Prompt",
                    interactive=False,
                    lines=4
                )
            
            # Context display showing retrieved content (read-only)
            with gr.Accordion("Retrieved Recipe Context", open=True):
                context_display = gr.Textbox(
                    label="Recipes sent to LLM as context",
                    interactive=False,
                    lines=8,
                    value="No context yet. Send a message to start."
                )
            
            # Token usage indicator (read-only, auto-updated)
            token_counter_display = gr.Textbox(
                label="Token Usage",
                value="Total Tokens: 0 / 2048",
                interactive=False
            )
        
        # ─────────────────────────────────────────────────────────
        # Right column: Video panel 
        # ─────────────────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### Video Demonstrations (per Step)")
            
            # Video player component
            video_player = gr.Video(label="Selected Video", height=300, autoplay=True)
            
            # TVideo info display (timestamp + metadata)
            video_info_display = gr.Markdown(
                value="*Select a video from the playlist below.*"
            )
            
            # Tabular playlist displaying ranked video segments
            # Includes Step column to show which instruction step each video belongs to
            gr.Markdown("**Playlist** (Click a row to play)")
            video_playlist_table = gr.Dataframe(
                headers=["Step", "Direction", "Food Type", "Similarity", "Start", "End", "Path"],
                interactive=False
            )
    
    # ─────────────────────────────────────────────────────────────
    # Events  Send button + Enter key submission
    # ─────────────────────────────────────────────────────────────
    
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
        # Clear input field after sending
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
        # Clear input field after sending
        fn=lambda: "",
        inputs=None,
        outputs=user_input_box
    )
    
    # ─────────────────────────────────────────────────────────────
    # Event (Task 3): Video selected from playlist
    # → loads video, seeks to timestamp, starts playback
    # ─────────────────────────────────────────────────────────────
    video_playlist_table.select(
        fn=handle_video_selection,
        inputs=[video_playlist_table],
        outputs=[video_player, video_info_display]
    )


# ─────────────────────────────────────────────────────────────────
# Launch
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Open http://localhost:7860 in your browser")
    print("Models will load automatically on first message")
    demo.launch(share=False, allowed_paths=["../data", CLIP_TEMP_DIR])
