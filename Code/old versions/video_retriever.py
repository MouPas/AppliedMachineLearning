"""
video_retriever.py

Retrieves video clips using CLIP-based semantic search.
Used by app.py as part of the RAG pipeline.
"""


import faiss
import pickle
import torch
import gc
from transformers import CLIPProcessor, CLIPModel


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
        # Note: CLIP features are already L2-normalized above,
        # so no additional faiss.normalize_L2() needed here.
        query_vector = query_embedding.reshape(1, -1).astype('float32')
        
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

