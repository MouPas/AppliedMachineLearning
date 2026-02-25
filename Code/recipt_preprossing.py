import pandas as pd
import numpy as np
import torch
import faiss
from sentence_transformers import SentenceTransformer
import pickle 
import sqlite3
import json
import os

#### Full version ### 
# Looking at the data

data_recipt = pd.read_csv('data/full_dataset_recipe.csv')
data_recipt.head()
data_recipt.info()

# Storing the metadata in sqli3 database
conn = sqlite3.connect('data/recipes.db')
data_recipt.to_sql('recipes', conn, if_exists='replace', index=False)
conn.close()

# Sentence embeddinger using MiniLM  for recipe title and instructions
model = SentenceTransformer('all-MiniLM-L6-v2')
model.eval()

                ##  Embeddings ### 

# Title embeddings
titles = data_recipt['title'].astype(str).tolist()
with torch.no_grad():
    title_embeddings = model.encode(
        titles, 
        batch_size=32, 
        show_progress_bar=True, 
        convert_to_numpy=True
    )


# Directions embeddings
instructions = [
    ' '.join(json.loads(inst)) if inst else '' 
    for inst in data_recipt['directions'].fillna('[]')
]

with torch.no_grad():
    instruction_embeddings = model.encode(
        instructions, 
        batch_size=32, 
        show_progress_bar=True, 
        convert_to_numpy=True
    )


recipe_ids = data_recipt['Unnamed: 0'].tolist()  
os.makedirs('data/indices', exist_ok=True)

## FAISS Index Creation ###

# Title embedidings normalization (Cosine Similarity) using FAISS
faiss.normalize_L2(title_embeddings)
title_index = faiss.IndexFlatIP(384)
title_index.add(title_embeddings.astype('float32'))
faiss.write_index(title_index, 'data/indices/title.faiss')

# Save metadata for title index
with open('data/indices/title_meta.pkl', 'wb') as f:
    pickle.dump({'recipe_ids': recipe_ids, 'titles': titles}, f)

# Instruction index (Cosine Similarity)
faiss.normalize_L2(instruction_embeddings)
instruction_index = faiss.IndexFlatIP(384)

# Add in batches to avoid memory issues
batch_size = 50000
for i in range(0, len(instruction_embeddings), batch_size):
    batch = instruction_embeddings[i:i+batch_size].astype('float32')
    instruction_index.add(batch)
    print(f"Added {min(i+batch_size, len(instruction_embeddings)):,}/{len(instruction_embeddings):,}")


# Save instruction index
os.makedirs('C:/temp_indices', exist_ok=True)
faiss.write_index(instruction_index, 'C:/temp_indices/instructions.faiss')

with open('C:/temp_indices/instructions_meta.pkl', 'wb') as f:
    pickle.dump({'recipe_ids': recipe_ids, 'instructions': instructions}, f)


# Test new
title_index = faiss.read_index('data/indices/title.faiss')
instruction_index = faiss.read_index('data/indices/instructions.faiss')
print(f"\nInstruction index: {instruction_index.ntotal:,} vectors")
print(f"Loaded {title_index.ntotal:,} vectors")

# Test:
for query in ["cake", "pasta"]:
    with torch.no_grad():
        q_emb = model.encode(query, convert_to_numpy=True).reshape(1, -1).astype('float32')
    faiss.normalize_L2(q_emb)
    dists, idxs = title_index.search(q_emb, k=3)
    print(f"\n'{query}':")
    for i, (idx, dist) in enumerate(zip(idxs[0], dists[0]), 1):
        print(f"  {i}. {titles[idx][:50]}... (similarity: {dist:.4f})")

# Title
query = "chocolate cake"
q_emb = model.encode(query, convert_to_numpy=True).reshape(1, -1).astype('float32')
faiss.normalize_L2(q_emb)

# Title search
print(f"Title Search for '{query}':")
dists_title, idxs_title = title_index.search(q_emb, k=5)
for i, (idx, dist) in enumerate(zip(idxs_title[0], dists_title[0]), 1):
    print(f"  {i}. {titles[idx][:60]}... (similarity: {dist:.4f})")

# Instruction search 
print(f"\nInstruction Search for '{query}':")
dists_instr, idxs_instr = instruction_index.search(q_emb, k=5)
for i, (idx, dist) in enumerate(zip(idxs_instr[0], dists_instr[0]), 1):
    print(f"  {i}. {instructions[idx][:60]}... (similarity: {dist:.4f})")



# Test with another query
query2 = "pasta italian recipe"
q_emb2 = model.encode(query2, convert_to_numpy=True).reshape(1, -1).astype('float32')
faiss.normalize_L2(q_emb2)
dists, idxs = title_index.search(q_emb2, k=5)

print(f"\nTitle Search for '{query2}':")
for i, (idx, dist) in enumerate(zip(idxs[0], dists[0]), 1):
    print(f"  {i}. {titles[idx][:60]}... (similarity: {dist:.4f})")







