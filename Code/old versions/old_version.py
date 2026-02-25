# Assignment 09 ChatBot Interface
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Loading tiny model and tokenizer
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="cpu"
)

model.eval()

# Prompt struture
"""
Prompt Format mit expliziten Tokens:

<|system|>
You are a helpful cooking assistant.
</|system|>

<|context|>
[generated context goes here]
</|context|>

<|user|>
How do I make pasta?
</|user|>

<|assistant|>
[Model generiert hier die Antwort]
"""


system_prompt = """You are a helpful cooking assistant. 
You provide concise and practical cooking advice.
Keep your answers short and to the point."""

context = ""  

# Conversation History
conversation_history = []

# Function to generate response
def build_prompt(system, context, history):
    """
    Builds the complete prompt
    
    Args:
        system: System prompt (string)
        context: Context block (string, empty or with recipes)
        history: List of {"role": "user"|"assistant", "content": "..."}
    
    Returns:
        String with complete prompt
    """
    
    prompt = f"<|system|>\n{system}\n</|system|>\n\n"
    prompt += f"<|context|>\n{context}\n</|context|>\n\n"
    
    for msg in history:
        role = msg["role"]
        content = msg["content"]
        prompt += f"<|{role}|>\n{content}\n</|{role}|>\n\n"  # ← Kein | vor >
    
    prompt += "<|assistant|>\n"
    
    return prompt




# Test History
test_history = [
    {"role": "user", "content": "How do I make scrambled eggs?"}
]

# Build Prompt
test_prompt = build_prompt(system_prompt, context, test_history)
print(test_prompt)

# Function to generate response from model  

def generate_response(prompt, max_new_tokens=150):
    """
    Generates response from model
    
    Args:
        prompt: Complete prompt string
        max_new_tokens: Maximum number of new tokens
    
    Returns:
        Generated response (string)
    """
    
    # Text to Tokens
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Token to Text
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # Extract response after <|assistant|>
    if "<|assistant|>" in generated_text:
        response = generated_text.split("<|assistant|>")[-1]
        response = response.replace("</|assistant|>", "").strip()
    else:
        response = generated_text
    
    return response

# TEST
response = generate_response(test_prompt, max_new_tokens=100)
print(f"\nAssistant: {response}")