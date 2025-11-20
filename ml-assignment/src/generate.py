"""
Main script to train and test the Trigram Language Model

This script:
1. Downloads "Alice's Adventures in Wonderland" from Project Gutenberg
2. Trains a Trigram model on the text
3. Generates sample sentences
"""

import requests
from ngram_model import TrigramModel


def download_alice_in_wonderland():
    """
    Download the text of Alice's Adventures in Wonderland from Project Gutenberg.
    
    Returns:
        str: The full text of the book
    """
    url = "https://www.gutenberg.org/files/11/11-0.txt"
    
    print("Downloading Alice's Adventures in Wonderland from Project Gutenberg...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()  # Raise an error for bad status codes
        print("Download completed successfully!")
        return response.text
    except requests.RequestException as e:
        print(f"Error downloading text: {e}")
        print("\nFalling back to local example corpus...")
        return None


def main():
    """Main execution function"""
    
    # Create and train the model
    print("\nInitializing Trigram Language Model...")
    model = TrigramModel()
    
    # Try to download training text
    text = download_alice_in_wonderland()
    
    if text is None:
        # Fallback to local example corpus if download fails
        try:
            with open("../data/example_corpus.txt", "r", encoding="utf-8") as f:
                text = f.read()
            print("Loaded local example corpus.")
        except FileNotFoundError:
            print("Error: Could not load training data.")
            return
    
    print("Training model...")
    model.fit(text)
    print(f"Training complete! Learned {len(model.counts)} unique contexts.")
    
    # Generate sample sentences
    print("\n" + "="*70)
    print("GENERATED TEXT SAMPLES (max 30 words each)")
    print("="*70 + "\n")
    
    for i in range(5):
        generated_text = model.generate(max_length=30)
        print(f"{i+1}. {generated_text}\n")
    
    print("="*70)


if __name__ == "__main__":
    main()
