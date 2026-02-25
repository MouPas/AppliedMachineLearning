"""
Assignment 10 - Task 2: CLIP-Based Video Clip Retrieval

VideoRetriever class that:
- Loads CLIP and FAISS indices from Assignment 8
- Encodes text queries with CLIP
- Performs similarity search
- Returns video metadata with timestamps
"""

import faiss
import pickle
import torch
from transformers import CLIPProcessor, CLIPModel

class VideoRetriever:
    
    def __init__(self, index_path, metadata_path, model_name='openai/clip-vit-base-patch32'):
        """
        Initialize video retriever with existing indices from Assignment 8
        
        Args:
            index_path: Path to FAISS index (.faiss)
            metadata_path: Path to metadata (.pkl)
            model_name: CLIP model name
        """
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.video_metadata = metadata['metadata']
        
        # Load CLIP
        self.clip_model = CLIPModel.from_pretrained(model_name)
        self.clip_processor = CLIPProcessor.from_pretrained(model_name)
        self.clip_model.eval()
    
    def search(self, query, k=3):
        """
        Search videos with text query
        
        Args:
            query: Natural language query
            k: Number of results
        
        Returns:
            List of (video_index, distance) tuples
        """
        # Encode text with CLIP
        inputs = self.clip_processor(text=query, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
            # Normalize (CLIP uses normalized embeddings)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            query_embedding = text_features.cpu().numpy()
        
        # Search FAISS
        query_vec = query_embedding.reshape(1, -1).astype('float32')
        distances, indices = self.index.search(query_vec, k)
        
        # Return results
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append((int(idx), float(dist)))
        
        return results
    
    def retrieve(self, query, k=3):
        """
        Full retrieval: search + metadata
        
        Args:
            query: Natural language query
            k: Number of results
        
        Returns:
            List of video metadata with distances
        """
        # Search
        search_results = self.search(query, k)
        
        # Get metadata
        videos = []
        for video_idx, distance in search_results:
            if video_idx < len(self.video_metadata):
                meta = self.video_metadata[video_idx].copy()
                meta['distance'] = distance
                videos.append(meta)
        
        return videos
    
    def format_results(self, videos):
        """
        Format video results for display
        
        Args:
            videos: List of video metadata dicts
        
        Returns:
            Formatted string
        """
        output = ""
        
        for i, video in enumerate(videos, 1):
            output += f"Video {i}: {video['food_type']}\n"
            output += f"  Recipe ID: {video['recipe_id']}\n"
            output += f"  Duration: {video['duration']:.1f}s\n"
            output += f"  Frames: {video['num_frames']}\n"
            output += f"  Distance: {video['distance']:.4f}\n"
            output += f"  Path: {video['video_path']}\n\n"
        
        return output

# ─────────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Paths from Assignment 8
    index_path = 'data/indices/video.faiss'
    metadata_path = 'data/indices/video_meta.pkl'
    
    # Initialize
    retriever = VideoRetriever(index_path, metadata_path)
    
    # Test queries
    test_queries = [
        "cutting vegetables",
        "mixing ingredients",
        "frying in pan"
    ]
    
    for query in test_queries:
        print(f"Query: '{query}'")
        print("-" * 70)
        
        videos = retriever.retrieve(query, k=3)
        
        print(f"Found {len(videos)} videos:\n")
        for video in videos:
            print(f"- {video['food_type']} (Recipe {video['recipe_id']})")
            print(f"  Distance: {video['distance']:.4f}")
        
        print("\n")
