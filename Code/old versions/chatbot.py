import re
import torch
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer


class RAGChatbot:
    """
    RAG Chatbot using TinyLlama for text generation.
    
    Generates responses based on retrieved recipe context.
    Includes token management, history truncation, and output validation.
    """
    
    def __init__(self, 
                 llm_model_name, #
                 max_context_tokens=2048, 
                 max_new_tokens=400,   
                 temperature=0.7): # parameter to control randomness in generation 
        self.llm_model_name = llm_model_name
        self.llm_model = None      # Lazy loading
        self.llm_tokenizer = None  # Lazy loading
        
        # Config
        self.max_context_tokens = max_context_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        
        # System prompt: Instructs LLM to produce numbered steps
        # This enables per-step video retrieval downstream
        self.system_prompt = """You are a helpful cooking assistant.
        Use the provided recipes as context to answer the user's question.
        Be concise and practical.
        Always format cooking instructions as numbered steps. Example:
        1. Preheat oven to 350 degrees.
        2. Mix flour and sugar in a bowl.
        3. Add eggs and stir until smooth."""

    
    # Model loading / unloading   
    
    def load_llm(self):
        """Load TinyLlama model. Only called when needed."""
        if self.llm_model is None:
            self.llm_tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                self.llm_model_name,
                torch_dtype=torch.float32,
                device_map="cpu"
            )
            self.llm_model.eval()
    
    def unload_llm(self): # important for my devive with limited RAM
        """Free LLM from memory."""
        if self.llm_model is not None:
            del self.llm_model
            del self.llm_tokenizer
            self.llm_model = None
            self.llm_tokenizer = None
            gc.collect()

    
    # Prompt construction    
    
    def build_prompt(self, user_query, recipe_context, conversation_history):
        """
        Build complete prompt in TinyLlama chat format.
        
        Structure:
        - System prompt (assistant behavior)
        - Context (retrieved recipes)
        - Conversation history (previous messages)
        - Current user query
        """
        prompt = f"<|system|>\n{self.system_prompt}\n\nContext:\n{recipe_context}\n"
        
        # Add conversation history
        for message in conversation_history:
            role = message["role"]
            content = message["content"]
            prompt += f"<|{role}|>\n{content}\n"
        
        # Add current user query
        prompt += f"<|user|>\n{user_query}\n"
        prompt += "<|assistant|>\n"
        
        return prompt

    
    # Token tracking and history truncation (from Task 9)
    
    
    def count_tokens(self, text):
        """Count tokens in text. Used for context window tracking."""
        self.load_llm()
        tokens = self.llm_tokenizer.encode(text)
        return len(tokens)
    
    def get_conversation_tokens(self, recipe_context, history):
        """Count total tokens for the full prompt with current history."""
        prompt = self.build_prompt("", recipe_context, history)
        return self.count_tokens(prompt)
    
    def truncate_history(self, history, recipe_context):
        """
        Truncate conversation history to fit within context window.
        
        Returns truncated history (does not modify in-place).
        Caller must overwrite original variable.
        
        Removes oldest message pairs (user+assistant) first
        until prompt fits within max_context_tokens - max_new_tokens.
        """
        max_tokens = self.max_context_tokens - self.max_new_tokens
        
        # Create copy to avoid modifying original
        truncated = history.copy()
        
        while len(truncated) > 0:
            current = self.get_conversation_tokens(recipe_context, truncated)
            if current <= max_tokens:
                break
            # Remove oldest pair (user + assistant) or single message
            if len(truncated) >= 2:
                truncated = truncated[2:]
            else:
                truncated = truncated[1:]
        
        return truncated

    
    # Output validation 
    
    
    def validate_response(self, response):
        """
        Validates model output.
        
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
        leaked_tokens = ["<|system|>", "<|user|>", "<|assistant|>"]
        for token in leaked_tokens:
            if token in response:
                return False, "I apologize, there was an error. Please try again."
        
        # Handle incomplete responses (cut off mid-sentence)
        # Instead of rejecting entirely, trim to last complete sentence
        response_stripped = response.strip()
        if response_stripped:
            last_char = response_stripped[-1]
            # If response doesn't end cleanly, try to trim to last full sentence
            if last_char not in ['.', '!', '?', '\n', ')', '"', "'"]:
                words = response_stripped.split()
                if len(words) > 5:  # Only trim if substantial text
                    # Find last sentence-ending punctuation
                    last_period = response_stripped.rfind('.')
                    last_excl = response_stripped.rfind('!')
                    last_quest = response_stripped.rfind('?')
                    last_end = max(last_period, last_excl, last_quest)
                    
                    if last_end > 0:
                        # Trim to last complete sentence
                        response = response_stripped[:last_end + 1]
                    # If no sentence ending found at all, keep as-is
                    # (better to show something than nothing)
        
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

    # ─────────────────────────────────────────────────────────────
    # Structured step parsing
    # ─────────────────────────────────────────────────────────────
    
    def parse_steps(self, response):
        """
        Parse instruction steps from LLM response.
        
        Tries multiple strategies in order:
        1. Numbered patterns: "Step 1:", "1.", "1)"
        2. Line-based: Split by newlines, treat each substantial line as a step
        
        Returns:
            list of dicts: [{"step_number": 1, "text": "..."}, ...]
            
        If no steps are found, returns the full response as a single step.
        This ensures downstream video retrieval always has something to work with.
        """
        steps = []
        
        # Strategy 1: Numbered patterns - "Step N:" or "N." or "N)"
        pattern = r'(?:Step\s*(\d+)\s*[:.]|(\d+)\s*[.)]\s*)'
        matches = list(re.finditer(pattern, response, re.IGNORECASE))
        
        if matches:
            for i, match in enumerate(matches):
                step_num = int(match.group(1) or match.group(2))
                start = match.end()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(response)
                step_text = response[start:end].strip()
                
                if step_text:
                    steps.append({
                        "step_number": step_num,
                        "text": step_text
                    })
        
        # Strategy 2: Line-based splitting
        # If no numbered steps found, split by newlines
        # Each line with >30 chars is treated as a step
        if not steps:
            lines = response.strip().split('\n')
            step_num = 1
            for line in lines:
                line = line.strip()
                # Skip short lines (headers, empty lines)
                if len(line) > 30:
                    # Remove leading bullets/dashes
                    line_clean = re.sub(r'^[-•*]\s*', '', line).strip()
                    if line_clean:
                        steps.append({
                            "step_number": step_num,
                            "text": line_clean
                        })
                        step_num += 1
        
        # Strategy 3: Sentence-based splitting
        # If still no steps, split by sentences
        if not steps:
            sentences = re.split(r'(?<=[.!?])\s+', response.strip())
            step_num = 1
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) > 20:
                    steps.append({
                        "step_number": step_num,
                        "text": sentence
                    })
                    step_num += 1
        
        # Final fallback: entire response as one step
        if not steps:
            steps.append({
                "step_number": 1,
                "text": response.strip()
            })
        
        return steps

    # ─────────────────────────────────────────────────────────────
    # Generation with validation
    # ─────────────────────────────────────────────────────────────
    
    def generate(self, prompt, max_new_tokens=None):
        """
        Generate response using TinyLlama.
        
        Matches original working implementation from assignment11_ui.py.
        Validation is available via validate_response() but not called here
        to avoid false positives with TinyLlama's output patterns.
        """
        self.load_llm()
        
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens
        
        # Tokenize
        inputs = self.llm_tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"]
        
        # Generate
        with torch.no_grad():
            outputs = self.llm_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=self.temperature,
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
        
        # Clean up any leaked role tokens
        for tag in ["<|assistant|>", "</|assistant|>", "<|user|>", "</|user|>", 
                     "<|system|>", "</|system|>", "<|context|>", "</|context|>"]:
            response = response.replace(tag, "")
        response = response.strip()
        
        return response