# Domain Name Generator

Simple tool to generate brandable, catchy domain names using AI.

## Quick Start

### 1. Download the Pre-trained Models

```bash
# Create models directory
mkdir -p models data

# Download forward model (~500MB)
wget https://storage.googleapis.com/this-word-does-not-exist-models/forward-dictionary-model-v1.tar.gz
tar -xzf forward-dictionary-model-v1.tar.gz -C models/

# Download blacklist (~10MB)
wget https://storage.googleapis.com/this-word-does-not-exist-models/blacklist.pickle.gz
gunzip -c blacklist.pickle.gz > data/blacklist.pickle
```

### 2. Install Dependencies

```bash
# Create conda environment (recommended)
conda env create -f cpu_deploy_environment.yml
conda activate title_maker_pro

# OR use pip
pip install torch transformers stanza tqdm
```

### 3. Generate Domain Names

```bash
# Basic usage - generate 20 domains
python generate_domains.py \
    --forward-model-path ./models/forward-dictionary-model-v1 \
    --blacklist-path ./data/blacklist.pickle

# Generate 50 short, creative domains
python generate_domains.py \
    --num 50 \
    --min-length 5 \
    --max-length 8 \
    --creativity 400 \
    --forward-model-path ./models/forward-dictionary-model-v1 \
    --blacklist-path ./data/blacklist.pickle

# Save to file
python generate_domains.py \
    --num 100 \
    --output domains.txt \
    --forward-model-path ./models/forward-dictionary-model-v1 \
    --blacklist-path ./data/blacklist.pickle

# Use quantization for faster generation (CPU)
python generate_domains.py \
    --num 30 \
    --quantize \
    --forward-model-path ./models/forward-dictionary-model-v1 \
    --blacklist-path ./data/blacklist.pickle
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--num` | 20 | Number of domains to generate |
| `--min-length` | 5 | Minimum word length |
| `--max-length` | 12 | Maximum word length |
| `--creativity` | 300 | Creativity level (50-500, higher = more unique) |
| `--quantize` | False | Use quantization for faster CPU generation |
| `--output` | - | Save to file instead of printing to console |
| `--no-filter` | False | Skip domain-friendly filtering |
| `--max-iterations` | 10 | Max generation attempts |

## Creativity Levels

- **50-100**: Conservative, dictionary-like words
- **200-300**: Balanced creativity (recommended)
- **400-500**: Highly creative, unique combinations

## Example Output

```
1. tremara
2. gloxify
3. pixalux
4. vortenza
5. nexaflow
6. crysteo
7. amplify
8. zenthora
9. lumivex
10. skytera
```

## Performance

- **First run**: ~30-60 seconds (model loading + Stanza download)
- **Subsequent runs**: ~5-10 seconds for 10 words
- **With quantization**: ~30% faster

## Filtering

The script automatically filters out:
- Real dictionary words (via blacklist)
- Words with hyphens, spaces, or special characters
- Words with excessive repeated letters (zzz, xxx, etc.)
- Words starting with numbers
- Proper nouns (capitalized words)

Use `--no-filter` to disable domain-friendly filtering.

## Tips for Better Results

1. **Adjust word length** for different domain styles:
   - Short (5-7): Premium, punchy domains
   - Medium (8-10): Balanced readability
   - Long (11-15): Descriptive, specific domains

2. **Tune creativity** based on your needs:
   - Lower for familiar-sounding words
   - Higher for unique, standout names

3. **Generate in batches** (100+) to get more variety:
   ```bash
   python generate_domains.py --num 100 --output candidates.txt
   ```

4. **Filter by starting letter** (post-process):
   ```bash
   python generate_domains.py --num 100 | grep "^[abc]"
   ```

## Future Enhancements

- [ ] Domain availability checking
- [ ] TLD recommendations (.com, .io, .ai, etc.)
- [ ] Phonetic scoring (ease of pronunciation)
- [ ] Trademark similarity checking
- [ ] Category-based generation (tech, fashion, food, etc.)

## Troubleshooting

### "Stanza downloading models..."
This is normal on first run. Stanza downloads NLP models (~100MB) once.

### Slow generation
- Use `--quantize` flag for 30% speedup on CPU
- Reduce `--num` or `--max-iterations`
- Consider using a GPU if available

### Not enough results
- Increase `--max-iterations` (default: 10)
- Increase `--creativity` for more variety
- Adjust `--min-length` and `--max-length` ranges

### "Model path does not exist"
Download the models from the URLs shown in the error message.
