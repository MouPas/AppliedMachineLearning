import cv2
import pandas as pd
import numpy as np
import torch
import faiss
import os
import pickle
import shutil
from pathlib import Path
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel

# Video Preprocessing for YouCookII Dataset
WINDOW_SIZE = 5  # seconds per clip
STRIDE = 2.5  # seconds overlap 
FRAMES_PER_CLIP = 5  # sample 5 frames per clip


# Find all videos in testing and validation splits
video_dir = Path('data/YouCookII_downscaled/videos')
video_files = []
for split in ['testing', 'validation']:
    split_path = video_dir / split
    if split_path.exists():
        video_files.extend(list(split_path.glob('*/*.mp4')))

print(f"Found {len(video_files)} videos") 


#NOTE: Change the name of the first column to 'video_id' in the label_foodtype.csv file for better mapping with video filenames.
foodtype_df = pd.read_csv('data/YouCookII_downscaled/label_foodtype.csv', sep=';')

# Create if necessary the first coluumn to "video_id"
if foodtype_df.columns[0] != 'video_id':
    foodtype_df.rename(columns={foodtype_df.columns[0]: 'video_id'}, inplace=True)


# Load food type labels
foodtype_df = pd.read_csv('data/YouCookII_downscaled/label_foodtype.csv', sep=';')
foodtype_dict = dict(zip(
    foodtype_df['video_id'].astype(str),
    foodtype_df['food_type']
))

foodtype_df.info()
foodtype_df.head()
################## Load CLIP

clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
clip_model.eval()

# Process videos
all_embeddings = []
all_metadata = []

for video_path in tqdm(video_files):
    cap = cv2.VideoCapture(str(video_path)) # OpenCV expects string paths
    fps = cap.get(cv2.CAP_PROP_FPS) # Get frames per second
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # Total number of frames
    duration = frame_count / fps if fps > 0 else 0 # Duration in seconds
    
    if fps == 0 or frame_count == 0: # Handle edge case of unreadable video
        cap.release()
        continue
    
    # Generate sliding windows
    window_frames = int(WINDOW_SIZE * fps)
    stride_frames = int(STRIDE * fps)
    
    clip_id = 0 # Unique ID for each clip within this video
    for start_frame in range(0, frame_count - window_frames + 1, stride_frames): # Ensure  enough frames for a full clip
        end_frame = start_frame + window_frames # End frame for this clip
        
        # Sample frames uniformly and ensure uniqueness
        frame_indices = np.linspace(start_frame, end_frame - 1, FRAMES_PER_CLIP)
        frame_indices = np.unique(frame_indices.astype(int))
        
        frames = []
        for frame_idx in frame_indices:
            _ = cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)  # Ignore return value
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
        
        if len(frames) == 0:
            continue
        
        # CLIP embedding
        inputs = clip_processor(images=frames, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            image_features = clip_model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Mean pooling over frames in this clip
        clip_embedding = image_features.mean(dim=0).cpu().numpy()
        all_embeddings.append(clip_embedding)
        
        # Use video filename (stem) as video_id for better mapping
        # Structure: .../videos/testing/recipe_folder/video_id.mp4
        video_id = video_path.stem  # filename without .mp4
        recipe_id = video_path.parent.name  # recipe folder
        
        # Try video_id first, fallback to recipe_id
        food_type = foodtype_dict.get(video_id, foodtype_dict.get(recipe_id, 'unknown'))
        
        all_metadata.append({
            'video_path': str(video_path),
            'video_id': video_id,
            'recipe_id': recipe_id,
            'food_type': food_type,
            'clip_id': clip_id,
            'start_time': start_frame / fps,
            'end_time': end_frame / fps,
            'duration': duration
        })
        
        clip_id += 1
    
    cap.release()

# Check if any clips were generated
if len(all_embeddings) == 0:
   raise RuntimeError("No clips generated. Check video paths, fps, or windowing parameters.")

print(f"Generated {len(all_embeddings)} clips from {len(video_files)} videos")


## FAISS Index Creation

# Stack embeddings
video_embeddings = np.stack(all_embeddings).astype('float32')

# Normalize for cosine similarity
print("Normalizing embeddings...")
faiss.normalize_L2(video_embeddings)

# Get embedding dimension dynamically
embedding_dim = video_embeddings.shape[1]
print(f"Embedding dimension: {embedding_dim}")

# FAISS index
video_index = faiss.IndexFlatIP(embedding_dim)
video_index.add(video_embeddings)

# Save to local temp first (avoid OneDrive sync issues)

temp_dir = Path('C:/temp_indices')
temp_dir.mkdir(parents=True, exist_ok=True)

print("Saving indices to temp directory...")
faiss.write_index(video_index, str(temp_dir / 'video.faiss'))
with open(temp_dir / 'video_meta.pkl', 'wb') as f:
    pickle.dump({'metadata': all_metadata}, f)

print("Copying to final location...")
final_dir = Path('data/indices')
final_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(temp_dir / 'video.faiss', final_dir / 'video.faiss')
shutil.copy(temp_dir / 'video_meta.pkl', final_dir / 'video_meta.pkl')

