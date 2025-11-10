#!/usr/bin/env python3
"""
Simple script to generate brandable domain name candidates.
Only generates words (no definitions) - optimized for speed.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import title_maker_pro.datasets as datasets
from title_maker_pro.word_generator import WordGenerator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_domain_candidates(
    word_generator,
    num_words=20,
    min_length=5,
    max_length=12,
    max_iterations=10,
    creativity=300,  # top_k parameter: higher = more creative
):
    """
    Generate domain name candidates (words only, no definitions).

    Args:
        word_generator: Initialized WordGenerator instance
        num_words: Number of words to generate
        min_length: Minimum word length
        max_length: Maximum word length
        max_iterations: Max generation iterations
        creativity: top_k parameter (50-500, higher = more creative)

    Returns:
        List of GeneratedWord objects (access via word.word)
    """
    logger.info(f"Generating {num_words} domain candidates...")
    logger.info(f"Parameters: length={min_length}-{max_length}, creativity={creativity}")

    start_time = time.time()

    words = datasets.ParsedDictionaryDefinitionDataset.generate_words_only(
        tokenizer=word_generator.tokenizer,
        model=word_generator.forward_model,
        num=num_words,
        max_iterations=max_iterations,
        blacklist=word_generator.blacklist,
        generation_args=dict(
            top_k=creativity,
            num_return_sequences=10,
            max_length=word_generator.approx_max_length,
            do_sample=True,
        ),
        dedupe_titles=True,
        filter_proper_nouns=True,
        min_word_length=min_length,
        max_word_length=max_length,
    )

    elapsed = time.time() - start_time
    logger.info(f"Generated {len(words)} words in {elapsed:.2f} seconds")

    return words


def filter_domain_friendly(words):
    """
    Additional filtering for domain-friendly characteristics.

    Args:
        words: List of GeneratedWord objects

    Returns:
        Filtered list of words
    """
    filtered = []

    for word in words:
        word_str = word.word.lower()

        # Skip words with problematic characters for domains
        if any(char in word_str for char in ['-', '_', ' ', "'", '"']):
            continue

        # Skip words that are hard to type/remember (too many consonants in a row)
        consonant_clusters = ['zzz', 'xxx', 'vvv', 'ttt', 'sss', 'rrr', 'ppp',
                             'nnn', 'mmm', 'lll', 'kkk', 'jjj', 'ggg', 'fff',
                             'ddd', 'ccc', 'bbb']
        if any(cluster in word_str for cluster in consonant_clusters):
            continue

        # Must start with a letter (not a number)
        if not word_str[0].isalpha():
            continue

        filtered.append(word)

    return filtered


def main():
    parser = argparse.ArgumentParser(
        description="Generate brandable domain name candidates using GPT-2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 20 domain candidates
  python generate_domains.py --forward-model-path ./models/forward --blacklist-path ./data/blacklist.pickle

  # Generate 50 short, creative domains
  python generate_domains.py --num 50 --min-length 5 --max-length 8 --creativity 400 \\
      --forward-model-path ./models/forward --blacklist-path ./data/blacklist.pickle

  # Save to file
  python generate_domains.py --num 100 --output domains.txt \\
      --forward-model-path ./models/forward --blacklist-path ./data/blacklist.pickle

Model files can be downloaded from:
  - Forward Model: https://storage.googleapis.com/this-word-does-not-exist-models/forward-dictionary-model-v1.tar.gz
  - Blacklist: https://storage.googleapis.com/this-word-does-not-exist-models/blacklist.pickle.gz
        """
    )

    # Required arguments
    parser.add_argument(
        "--forward-model-path",
        type=str,
        required=True,
        help="Path to forward model (word -> definition)"
    )
    parser.add_argument(
        "--blacklist-path",
        type=str,
        required=True,
        help="Path to blacklist file (filters real words)"
    )

    # Optional arguments
    parser.add_argument(
        "--num",
        type=int,
        default=20,
        help="Number of domains to generate (default: 20)"
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=5,
        help="Minimum word length (default: 5)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=12,
        help="Maximum word length (default: 12)"
    )
    parser.add_argument(
        "--creativity",
        type=int,
        default=300,
        help="Creativity level 50-500, higher = more unique (default: 300)"
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Use quantization for faster CPU inference"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file path (default: print to console)"
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Skip domain-friendly filtering"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Max generation iterations (default: 10)"
    )

    args = parser.parse_args()

    # Validate paths
    if not Path(args.forward_model_path).exists():
        logger.error(f"Forward model path does not exist: {args.forward_model_path}")
        logger.info("\nDownload the model from:")
        logger.info("https://storage.googleapis.com/this-word-does-not-exist-models/forward-dictionary-model-v1.tar.gz")
        sys.exit(1)

    if not Path(args.blacklist_path).exists():
        logger.error(f"Blacklist path does not exist: {args.blacklist_path}")
        logger.info("\nDownload the blacklist from:")
        logger.info("https://storage.googleapis.com/this-word-does-not-exist-models/blacklist.pickle.gz")
        sys.exit(1)

    # Initialize generator
    logger.info("Loading models (this may take 30-60 seconds on first run)...")
    word_generator = WordGenerator(
        device="cpu",
        forward_model_path=args.forward_model_path,
        inverse_model_path=None,  # Not needed for word generation
        blacklist_path=args.blacklist_path,
        quantize=args.quantize,
        is_urban=False,
    )
    logger.info("Models loaded successfully!")

    # Generate words
    words = generate_domain_candidates(
        word_generator=word_generator,
        num_words=args.num,
        min_length=args.min_length,
        max_length=args.max_length,
        max_iterations=args.max_iterations,
        creativity=args.creativity,
    )

    # Apply domain-friendly filtering
    if not args.no_filter:
        original_count = len(words)
        words = filter_domain_friendly(words)
        filtered_count = original_count - len(words)
        if filtered_count > 0:
            logger.info(f"Filtered out {filtered_count} non-domain-friendly words")

    # Output results
    word_list = [word.word.lower() for word in words]

    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            for word in word_list:
                f.write(f"{word}\n")
        logger.info(f"Wrote {len(word_list)} domains to {output_path}")
    else:
        print("\n" + "="*50)
        print("GENERATED DOMAIN CANDIDATES")
        print("="*50)
        for i, word in enumerate(word_list, 1):
            print(f"{i:3d}. {word}")
        print("="*50)

    logger.info("Done!")


if __name__ == "__main__":
    main()
