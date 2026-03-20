# tokenizer.py
# Converts text to numbers and back.
# This is exactly what GPT does before processing any prompt.

class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.char_to_int = { ch:i for i,ch in enumerate(self.chars) }
        self.int_to_char = { i:ch for i,ch in enumerate(self.chars) }
        print(f"Vocabulary size: {self.vocab_size} unique characters")
        print(f"Characters: {''.join(self.chars)}")
    
    def encode(self, text):
        return [self.char_to_int[c] for c in text]
    
    def decode(self, integers):
        return ''.join([self.int_to_char[i] for i in integers])

if __name__ == "__main__":
    sample_text = "hello world, this is quantsense"
    tokenizer = CharTokenizer(sample_text)
    encoded = tokenizer.encode("hello")
    print(f"\n'hello' encoded: {encoded}")
    decoded = tokenizer.decode(encoded)
    print(f"decoded back: {decoded}")