import os
from transformers import T5TokenizerFast
from collections import Counter

def load_lines(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def compute_statistics(data_folder='data'):
    tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
    
    # Load data
    train_nl = load_lines(os.path.join(data_folder, 'train.nl'))
    train_sql = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_nl = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_sql = load_lines(os.path.join(data_folder, 'dev.sql'))
    
    print("=" * 80)
    print("TABLE 1: Data Statistics BEFORE Pre-processing")
    print("=" * 80)
    
    # Statistics for train
    train_nl_tokens = [tokenizer.encode(text) for text in train_nl]
    train_sql_tokens = [tokenizer.encode(sql) for sql in train_sql]
    train_nl_vocab = set([token for tokens in train_nl_tokens for token in tokens])
    train_sql_vocab = set([token for tokens in train_sql_tokens for token in tokens])
    
    print("\nTRAIN SET:")
    print(f"Number of examples: {len(train_nl)}")
    print(f"Mean sentence length (tokens): {sum(len(t) for t in train_nl_tokens) / len(train_nl_tokens):.2f}")
    print(f"Mean SQL query length (tokens): {sum(len(t) for t in train_sql_tokens) / len(train_sql_tokens):.2f}")
    print(f"Vocabulary size (natural language): {len(train_nl_vocab)}")
    print(f"Vocabulary size (SQL): {len(train_sql_vocab)}")
    
    # Statistics for dev
    dev_nl_tokens = [tokenizer.encode(text) for text in dev_nl]
    dev_sql_tokens = [tokenizer.encode(sql) for sql in dev_sql]
    dev_nl_vocab = set([token for tokens in dev_nl_tokens for token in tokens])
    dev_sql_vocab = set([token for tokens in dev_sql_tokens for token in tokens])
    
    print("\nDEV SET:")
    print(f"Number of examples: {len(dev_nl)}")
    print(f"Mean sentence length (tokens): {sum(len(t) for t in dev_nl_tokens) / len(dev_nl_tokens):.2f}")
    print(f"Mean SQL query length (tokens): {sum(len(t) for t in dev_sql_tokens) / len(dev_sql_tokens):.2f}")
    print(f"Vocabulary size (natural language): {len(dev_nl_vocab)}")
    print(f"Vocabulary size (SQL): {len(dev_sql_vocab)}")
    
    print("\n" + "=" * 80)
    print("TABLE 2: Data Statistics AFTER Pre-processing")
    print("=" * 80)
    print("\nData processing applied:")
    print("- Added schema context to each natural language query")
    print("- Format: 'translate to SQL: {question} | database schema: {schema}'")
    
    # Load schema
    schema_path = os.path.join(data_folder, 'flight_database.schema')
    with open(schema_path, 'r') as f:
        schema = f.read().strip()
    
    # Statistics after preprocessing (with schema)
    train_processed = [f"translate to SQL: {text} | database schema: {schema}" for text in train_nl]
    dev_processed = [f"translate to SQL: {text} | database schema: {schema}" for text in dev_nl]
    
    train_processed_tokens = [tokenizer.encode(text, truncation=True, max_length=512) for text in train_processed]
    dev_processed_tokens = [tokenizer.encode(text, truncation=True, max_length=512) for text in dev_processed]
    train_processed_vocab = set([token for tokens in train_processed_tokens for token in tokens])
    dev_processed_vocab = set([token for tokens in dev_processed_tokens for token in tokens])
    
    print("\nTRAIN SET (after preprocessing):")
    print(f"Mean sentence length (tokens): {sum(len(t) for t in train_processed_tokens) / len(train_processed_tokens):.2f}")
    print(f"Mean SQL query length (tokens): {sum(len(t) for t in train_sql_tokens) / len(train_sql_tokens):.2f}")
    print(f"Vocabulary size (natural language): {len(train_processed_vocab)}")
    print(f"Vocabulary size (SQL): {len(train_sql_vocab)}")
    
    print("\nDEV SET (after preprocessing):")
    print(f"Mean sentence length (tokens): {sum(len(t) for t in dev_processed_tokens) / len(dev_processed_tokens):.2f}")
    print(f"Mean SQL query length (tokens): {sum(len(t) for t in dev_sql_tokens) / len(dev_sql_tokens):.2f}")
    print(f"Vocabulary size (natural language): {len(dev_processed_vocab)}")
    print(f"Vocabulary size (SQL): {len(dev_sql_vocab)}")
    
    print("\n" + "=" * 80)
    print("TABLE 3: T5 Fine-tuning Configuration")
    print("=" * 80)
    
    print("\nData processing:")
    print("  - Prepended task prefix: 'translate to SQL:'")
    print("  - Appended database schema to each input")
    print("  - Truncation to max_length=512 tokens")
    
    print("\nTokenization:")
    print("  - Tokenizer: T5TokenizerFast from 'google-t5/t5-small'")
    print("  - Encoder input: Natural language query + schema")
    print("  - Decoder input: SQL query with teacher forcing")
    print("  - Special tokens: PAD_IDX = 0 for padding")
    
    print("\nArchitecture:")
    print("  - Model: T5ForConditionalGeneration (T5-small)")
    print("  - Fine-tuned entire model (all layers)")
    print("  - Pretrained checkpoint: 'google-t5/t5-small'")
    
    print("\nHyperparameters:")
    print("  - Learning rate: 1e-3")
    print("  - Batch size: 32")
    print("  - Optimizer: AdamW (eps=1e-8, betas=(0.9, 0.999))")
    print("  - Scheduler: Cosine with warmup")
    print("  - Warmup epochs: 1")
    print("  - Max epochs: 10")
    print("  - Patience: 3 epochs")
    print("  - Weight decay: 0.001")
    print("  - Generation: Beam search with num_beams=5")
    
    print("\n" + "=" * 80)
    print("TABLE 4: Development and Test Results")
    print("=" * 80)
    print("\nYou need to fill this from your training output:")
    print("\nDev Results:")
    print("  T5 fine-tuned Full model:")
    print("    Query EM: [Check your training log - 'SQL EM']")
    print("    F1 score: [Check your training log - 'Record F1']")
    print("\nTest Results:")
    print("  T5 fine-tuning:")
    print("    Query EM: [Will be shown on Gradescope leaderboard]")
    print("    F1 score: [Will be shown on Gradescope leaderboard]")
    
    print("\n" + "=" * 80)
    print("From your training output (Epoch 5):")
    print("  Dev Record F1: 0.7110 (71.10%)")
    print("  Dev Record EM: 0.6330 (63.30%)")
    print("  Dev SQL EM: 0.4485 (44.85%)")
    print("  Dev Error Rate: 13.73%")
    print("=" * 80)

if __name__ == "__main__":
    compute_statistics()