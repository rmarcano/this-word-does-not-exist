#!/usr/bin/env python3
"""
Example showing how to use the domain generator programmatically
"""

import sys
from pathlib import Path

# Add the project to path
sys.path.insert(0, str(Path(__file__).parent))

from title_maker_pro.word_generator import WordGenerator
import title_maker_pro.datasets as datasets


def generate_domains_programmatically():
    """
    Example of using the word generator as a library
    """

    # Initialize the generator
    # NOTE: Update these paths to your actual model locations
    word_generator = WordGenerator(
        device="cpu",
        forward_model_path="./models/forward-dictionary-model-v1",
        inverse_model_path=None,  # Optional - not needed for basic generation
        blacklist_path="./data/blacklist.pickle",
        quantize=True,  # Faster on CPU
        is_urban=False,
    )

    print("Generating 10 domain candidates...")

    # Generate words only (no definitions)
    words = datasets.ParsedDictionaryDefinitionDataset.generate_words_only(
        tokenizer=word_generator.tokenizer,
        model=word_generator.forward_model,
        num=10,
        max_iterations=5,
        blacklist=word_generator.blacklist,
        generation_args=dict(
            top_k=300,  # Creativity level
            num_return_sequences=10,
            max_length=word_generator.approx_max_length,
            do_sample=True,
        ),
        dedupe_titles=True,
        filter_proper_nouns=True,
        min_word_length=5,
        max_word_length=12,
    )

    print("\nGenerated domains:")
    for i, word in enumerate(words, 1):
        print(f"{i:2d}. {word.word.lower()}")

    return [word.word.lower() for word in words]


def generate_themed_domains():
    """
    Generate domains based on a theme/definition
    (Requires inverse model to be loaded)
    """

    word_generator = WordGenerator(
        device="cpu",
        forward_model_path="./models/forward-dictionary-model-v1",
        inverse_model_path="./models/inverse-dictionary-model-v1",  # Required for this
        blacklist_path="./data/blacklist.pickle",
        quantize=True,
    )

    themes = [
        "fast digital communication",
        "cloud storage platform",
        "artificial intelligence tool",
        "social networking service",
    ]

    print("\nGenerating themed domains:")
    for theme in themes:
        print(f"\nTheme: '{theme}'")
        word = word_generator.generate_word_from_definition(theme)
        if word:
            print(f"  → {word.word.lower()}")
        else:
            print(f"  → (failed to generate)")


def filter_by_criteria(words, starts_with=None, contains=None, ends_with=None):
    """
    Example of custom filtering
    """
    filtered = []

    for word in words:
        word_lower = word.lower()

        if starts_with and not word_lower.startswith(starts_with):
            continue

        if contains and contains not in word_lower:
            continue

        if ends_with and not word_lower.endswith(ends_with):
            continue

        filtered.append(word)

    return filtered


if __name__ == "__main__":
    print("="*60)
    print("Domain Generator - Programmatic Usage Examples")
    print("="*60)

    # Example 1: Basic generation
    domains = generate_domains_programmatically()

    # Example 2: Filter results
    print("\n" + "="*60)
    print("Filtering examples:")
    print("="*60)

    # Domains starting with 'a' or 'v'
    a_domains = filter_by_criteria(domains, starts_with='a')
    v_domains = filter_by_criteria(domains, starts_with='v')

    if a_domains:
        print(f"\nDomains starting with 'a': {', '.join(a_domains)}")
    if v_domains:
        print(f"Domains starting with 'v': {', '.join(v_domains)}")

    # Domains containing 'tech' or 'flow'
    tech_domains = filter_by_criteria(domains, contains='tech')
    flow_domains = filter_by_criteria(domains, contains='flow')

    if tech_domains:
        print(f"\nDomains containing 'tech': {', '.join(tech_domains)}")
    if flow_domains:
        print(f"Domains containing 'flow': {', '.join(flow_domains)}")

    # Example 3: Check if domain already exists
    print("\n" + "="*60)
    print("Checking against blacklist (real words):")
    print("="*60)

    test_words = ["google", "facebook", "tremara", "gloxify"]
    for word in test_words:
        exists = word_generator.probably_real_word(word)
        status = "❌ Real word" if exists else "✓ Available"
        print(f"{word:15s} - {status}")

    # Uncomment to run themed generation (requires inverse model)
    # print("\n" + "="*60)
    # generate_themed_domains()
