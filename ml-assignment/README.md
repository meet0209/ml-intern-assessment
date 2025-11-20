# Trigram Language Model

This directory contains the implementation of a Trigram (N=3) Language Model that learns statistical patterns from text and generates new sentences.

## How to Run

### Setup

1. Install required dependencies:
```bash
pip install -r ../requirements.txt
```

### Training and Generation

**Option 1: Run with Alice in Wonderland (Recommended)**

This will automatically download the text from Project Gutenberg and train the model:

```bash
cd src
python generate.py
```

**Expected output:**
- Downloads "Alice's Adventures in Wonderland" from Project Gutenberg
- Trains the trigram model (learns ~2,756 unique contexts)
- Generates 5 sample sentences

**Option 2: Run with Custom Text**

You can modify `generate.py` to use your own text corpus.

### Running Tests

To verify the implementation works correctly:

```bash
# From the ml-assignment directory
pytest tests/test_ngram.py -v
```

## Implementation Details

The `TrigramModel` class in `src/ngram_model.py` includes:

- **`__init__()`**: Initializes the model with nested dictionaries for counts and probabilities
- **`fit(text)`**: Trains the model on input text
  - Cleans and preprocesses text
  - Tokenizes into sentences
  - Counts trigrams
  - Calculates conditional probabilities
- **`generate(max_length)`**: Generates new text using probabilistic sampling

## Key Features

✅ Text preprocessing with lowercasing and punctuation handling  
✅ Sentence boundary markers (`<SOS>`, `<EOS>`)  
✅ Nested dictionary storage for efficient O(1) lookup  
✅ Conditional probability calculation  
✅ **Probabilistic sampling** for diverse text generation  
✅ Graceful handling of unknown contexts and edge cases  

## Design Choices

For detailed explanations of design decisions, please see [evaluation.md](evaluation.md).

## Task 2: Scaled Dot-Product Attention (Optional)

The attention mechanism implementation is in the `attention/` directory. See the attention README for details.
