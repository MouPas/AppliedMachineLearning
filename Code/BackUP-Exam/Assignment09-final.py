"""
Chatbot - Fixed Version
Fixes:
- Truncation bug: Now overwrites original history
- Improved output validation: Detects incomplete outputs
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="cpu"
)
model.eval()

# Config
max_context_tokens = 2048
max_new_tokens = 150
temperature = 0.7

system_prompt = """You are a helpful cooking assistant.
Provide concise, practical cooking advice.
Follow these rules:
- Keep answers short and to the point
- Use simple language
- No meta-commentary
- If you don't know something, say so briefly
- Stay on topic (cooking only)"""

context = ""
conversation_history = []

# ─────────────────────────────────────────────────────────────────
# Prompt construction
# ─────────────────────────────────────────────────────────────────

def build_prompt(system, context, history):
    prompt = f"<|system|>\n{system}\n</|system|>\n\n"
    prompt += f"<|context|>\n{context}\n</|context|>\n\n"
    
    for msg in history:
        role = msg["role"]
        content = msg["content"]
        prompt += f"<|{role}|>\n{content}\n</|{role}|>\n\n"
    
    prompt += "<|assistant|>\n"
    return prompt

# ─────────────────────────────────────────────────────────────────
# Token tracking
# ─────────────────────────────────────────────────────────────────

def count_tokens(text):
    tokens = tokenizer.encode(text)
    return len(tokens)

def get_conversation_tokens(system, context, history):
    prompt = build_prompt(system, context, history)
    return count_tokens(prompt)

def truncate_history(history, max_tokens, system, context):
    """
    Returns truncated history (does not modify in-place)
    Caller must overwrite original variable
    """
    # Create copy to avoid modifying original
    truncated = history.copy()
    
    while len(truncated) > 0:
        current = get_conversation_tokens(system, context, truncated)
        if current <= max_tokens:
            break
        if len(truncated) >= 2:
            truncated = truncated[2:]
        else:
            truncated = truncated[1:]
    
    return truncated

# ─────────────────────────────────────────────────────────────────
# Improved output validation
# ─────────────────────────────────────────────────────────────────

def validate_response(response):
    """
    Validates model output
    
    Checks for:
    - Empty responses
    - Incomplete outputs (cut off mid-sentence)
    - Degenerate outputs (repetitive text)
    - Leaked role tokens
    
    Returns:
        tuple: (is_valid, cleaned_response)
    """
    
    # Check empty
    if not response or len(response.strip()) == 0:
        return False, "I apologize, I couldn't generate a response. Please try again."
    
    # Check for leaked tokens
    leaked_tokens = ["<|system|>", "<|user|>", "<|context|>", "</|system|>", "</|user|>"]
    for token in leaked_tokens:
        if token in response:
            return False, "I apologize, there was an error. Please try again."
    
    # Check incomplete (ends mid-sentence)
    response_stripped = response.strip()
    if response_stripped:
        last_char = response_stripped[-1]
        # Valid endings: . ! ? or newline
        if last_char not in ['.', '!', '?', '\n', ')', '"', "'"]:
            # Check if it looks like it was cut off
            words = response_stripped.split()
            if len(words) > 5:  # Only flag if substantial text
                return False, "I apologize, my response was incomplete. Please try rephrasing your question."
    
    # Check degenerate (repetitive)
    words = response.split()
    if len(words) > 10:
        # Check if same word repeats too much
        word_counts = {}
        for word in words:
            word_lower = word.lower().strip('.,!?')
            word_counts[word_lower] = word_counts.get(word_lower, 0) + 1
        
        # If any word appears >30% of total, likely degenerate
        for word, count in word_counts.items():
            if count > len(words) * 0.3 and len(word) > 2:  # Ignore short words like "a", "I"
                return False, "I apologize, I couldn't provide a clear answer. Please rephrase."
    
    # Check minimum length
    if len(words) < 3:
        return False, "I apologize, my response was too brief. Please try again."
    
    # Check for obvious repetition patterns
    text_lower = response.lower()
    # Simple check: does a 5-word sequence repeat?
    if len(words) > 10:
        for i in range(len(words) - 5):
            sequence = ' '.join(words[i:i+5])
            if text_lower.count(sequence.lower()) > 2:
                return False, "I apologize, my response had errors. Please try again."
    
    return True, response

# ─────────────────────────────────────────────────────────────────
# Generation with validation
# ─────────────────────────────────────────────────────────────────

def generate_response(prompt, max_tokens=max_new_tokens):
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # Extract after <|assistant|>
    if "<|assistant|>" in generated_text:
        response = generated_text.split("<|assistant|>")[-1]
    else:
        response = generated_text
    
    # Clean leaked tokens
    response = response.replace("</|assistant|>", "")
    response = response.replace("<|user|>", "")
    response = response.replace("<|system|>", "")
    response = response.strip()
    
    # Stop at markers
    for marker in ["<|", "</|"]:
        if marker in response:
            response = response.split(marker)[0].strip()
    
    # Validate
    is_valid, validated_response = validate_response(response)
    
    return validated_response

# ─────────────────────────────────────────────────────────────────
# Chat loop with fixed truncation
# ─────────────────────────────────────────────────────────────────

def chat():
    global conversation_history  # Important: we modify the global variable
    
    print("Cooking Assistant (type 'quit' to exit)")
    print()
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit']:
            break
        
        if user_input.lower() == 'history':
            for msg in conversation_history:
                print(f"{msg['role']}: {msg['content'][:60]}...")
            continue
        
        if user_input.lower() == 'tokens':
            tokens = get_conversation_tokens(system_prompt, context, conversation_history)
            print(f"Tokens: {tokens}/{max_context_tokens}")
            continue
        
        if not user_input:
            continue
        
        # Add user message
        conversation_history.append({"role": "user", "content": user_input})
        
        # FIX: Overwrite original history with truncated version
        conversation_history = truncate_history(
            conversation_history,
            max_context_tokens - max_new_tokens,
            system_prompt,
            context
        )
        
        # Generate
        prompt = build_prompt(system_prompt, context, conversation_history)
        response = generate_response(prompt)
        
        # Add assistant response
        conversation_history.append({"role": "assistant", "content": response})
        
        # Output
        print(f"Assistant: {response}\n")

# ─────────────────────────────────────────────────────────────────
# RAG ARCHITECTURE DOCUMENTATION
# ─────────────────────────────────────────────────────────────────

"""
RAG INTEGRATION PLAN (Assignment 10)

[Same as before - full documentation here]
"""

# Start chat
chat()