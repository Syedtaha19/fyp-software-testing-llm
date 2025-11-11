#!/usr/bin/env python3
"""Dataset curation for Llama-3.2-3B-Instruct fine-tuning with QLoRA.

Usage:
  python curate_dataset.py \
    --input_methods input.methods.txt \
    --output_tests output.tests.txt \
    --out_dir /workspace/finetuning/dataset \
    --train_frac 0.85 \
    --val_frac 0.05
"""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
from typing import List, Dict, Tuple

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from tqdm import tqdm

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
MAX_TOTAL_TOKENS = 3072
MIN_OUTPUT_RATIO = 0.25
TRAIN_FRACTION = 0.85
VAL_FRACTION = 0.05
RANDOM_SEED = 42

INSTRUCTION_TEMPLATE = """[INSTRUCTION]
Generate a complete JUnit test method for the focal method below.

Requirements:
- Use @Test annotation
- Test method name should describe what is being tested (e.g., testMethodName_Scenario_ExpectedBehavior)
- Include necessary setup/initialization (objects, test data, mocks)
- Test normal cases, edge cases, and error conditions where applicable
- Use appropriate JUnit assertions:
  * assertEquals, assertNotEquals for value comparison
  * assertTrue, assertFalse for boolean conditions
  * assertNull, assertNotNull for null checks
  * assertThrows, assertDoesNotThrow for exception handling
  * assertArrayEquals for array comparison
- For simple methods (getters/setters/utilities): write focused, direct tests
- For complex methods (business logic/algorithms): test multiple scenarios and branches
- Include edge cases: nulls, empty collections, boundary values, exceptions
- No comments in code

[CONTEXT - FOCAL METHOD]
{method_source}

[EXPECTED OUTPUT]
{test_source}"""

def strip_comments(code: str) -> str:
    """Remove single-line and multi-line comments."""
    code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)

    def strip_line(line: str) -> str:
        pos = line.find('//')
        if pos == -1:
            return line
        if line[:pos].count('"') % 2 == 1:
            return line
        return line[:pos]

    return '\n'.join(strip_line(l) for l in code.split('\n'))

def sort_imports(code: str) -> str:
    """Extract imports, sort them, and place after package declaration."""
    lines = code.split('\n')
    package = []
    imports = []
    other = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith('package '):
            package.append(line)
        elif stripped.startswith('import '):
            imports.append(stripped)
        else:
            other.append(line)

    imports.sort()

    # Reconstruct: package + sorted imports + body
    parts = []
    if package:
        parts.append('\n'.join(package))
    if imports:
        parts.append('\n'.join(imports))
    body = '\n'.join([ln for ln in other if ln.strip() != '' or parts == []])
    return '\n\n'.join([p for p in parts if p] + [body]).strip()

def normalize_whitespace(code: str) -> str:
    """Normalize excessive blank lines and trailing whitespace."""
    # Remove trailing whitespace from each line
    lines = [line.rstrip() for line in code.split('\n')]

    # Collapse multiple blank lines into at most 2
    normalized = []
    blank_count = 0
    for line in lines:
        if line == '':
            blank_count += 1
            if blank_count <= 2:
                normalized.append(line)
        else:
            blank_count = 0
            normalized.append(line)

    return '\n'.join(normalized).strip()

def normalize_assertions(code: str) -> str:
    """
    Normalize AssertJ assertions to JUnit for eval alignment.

    Converts common AssertJ patterns to JUnit equivalents:
    - assertThat(x).isEqualTo(y) → assertEquals(y, x)
    - assertThat(x).isNotEqualTo(y) → assertNotEquals(y, x)
    - assertThat(x).isTrue() → assertTrue(x)
    - assertThat(x).isFalse() → assertFalse(x)
    - assertThat(x).isNull() → assertNull(x)
    - assertThat(x).isNotNull() → assertNotNull(x)
    """
    # Handle simple patterns with regex
    # Pattern: assertThat(actual).isEqualTo(expected)
    code = re.sub(
        r'assertThat\(([^)]+)\)\.isEqualTo\(([^)]+)\)',
        r'assertEquals(\2, \1)',
        code
    )

    # Pattern: assertThat(actual).isNotEqualTo(expected)
    code = re.sub(
        r'assertThat\(([^)]+)\)\.isNotEqualTo\(([^)]+)\)',
        r'assertNotEquals(\2, \1)',
        code
    )

    # Pattern: assertThat(condition).isTrue()
    code = re.sub(
        r'assertThat\(([^)]+)\)\.isTrue\(\)',
        r'assertTrue(\1)',
        code
    )

    # Pattern: assertThat(condition).isFalse()
    code = re.sub(
        r'assertThat\(([^)]+)\)\.isFalse\(\)',
        r'assertFalse(\1)',
        code
    )

    # Pattern: assertThat(value).isNull()
    code = re.sub(
        r'assertThat\(([^)]+)\)\.isNull\(\)',
        r'assertNull(\1)',
        code
    )

    # Pattern: assertThat(value).isNotNull()
    code = re.sub(
        r'assertThat\(([^)]+)\)\.isNotNull\(\)',
        r'assertNotNull(\1)',
        code
    )

    return code

def run_google_java_format(code: str, formatter_path: str) -> str:
    """Run google-java-format on the code if available."""
    if not formatter_path or not os.path.exists(formatter_path):
        return code

    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.java', delete=False) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        result = subprocess.run(
            ['java', '-jar', formatter_path, tmp_path],
            capture_output=True,
            text=True,
            timeout=5
        )

        os.unlink(tmp_path)

        if result.returncode == 0:
            return result.stdout
        return code
    except Exception:
        return code

def canonicalize(code: str, formatter_path: str = None) -> str:
    """Full canonicalization pipeline."""
    code = strip_comments(code)
    code = sort_imports(code)
    code = normalize_whitespace(code)
    code = normalize_assertions(code)

    if formatter_path:
        code = run_google_java_format(code, formatter_path)

    return code.strip()

def has_test_annotation(test: str) -> bool:
    """Check if test contains @Test annotation."""
    return '@Test' in test

def has_assertion(test: str) -> bool:
    """Check if test contains at least one assert* statement."""
    return re.search(r'\bassert\w*\(', test) is not None

def is_valid_test(test: str) -> bool:
    """Test must have @Test and at least one assert*."""
    return has_test_annotation(test) and has_assertion(test)

def count_tokens(tokenizer, text: str) -> int:
    """Count tokens using the Llama tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False))

def proportional_truncate(tokenizer, method: str, test: str, max_total: int, min_output_ratio: float) -> Tuple[bool, str, str, Dict[str, int]]:
    """
    Proportionally truncate method and test to fit within max_total tokens.

    Instead of rigid per-side caps (MAX_IN=1536, MAX_OUT=768), this allocates
    tokens proportionally while ensuring output gets at least min_output_ratio.

    Uses token-level truncation (not character-level) to avoid corrupting Java structure.

    Args:
        tokenizer: The tokenizer to use
        method: The method code
        test: The test code
        max_total: Maximum total tokens allowed
        min_output_ratio: Minimum ratio of tokens for output (e.g., 0.25 = 25%)

    Returns:
        (success, truncated_method, truncated_test, stats)
        - success: True if sample fits within constraints
        - truncated_method: Potentially truncated method
        - truncated_test: Potentially truncated test
        - stats: Token count statistics
    """
    # Tokenize to get actual token IDs
    input_ids = tokenizer.encode(method, add_special_tokens=False)
    output_ids = tokenizer.encode(test, add_special_tokens=False)

    input_tokens = len(input_ids)
    output_tokens = len(output_ids)
    total_tokens = input_tokens + output_tokens

    stats = {
        'input_tokens': input_tokens,
        'output_tokens': output_tokens,
        'total_tokens': total_tokens
    }

    # If already fits, return as-is
    if total_tokens <= max_total:
        return True, method, test, stats

    # Calculate minimum tokens for output
    min_output_tokens = int(max_total * min_output_ratio)

    # If output alone exceeds max_total, reject
    if output_tokens > max_total:
        return False, method, test, stats

    # If output is below minimum after proportional allocation, reject
    if output_tokens < min_output_tokens and input_tokens > (max_total - min_output_tokens):
        return False, method, test, stats

    # Allocate tokens proportionally
    if output_tokens < min_output_tokens:
        # Output is small enough, give it all its tokens
        allocated_output = output_tokens
        allocated_input = max_total - allocated_output
    else:
        # Proportional allocation
        ratio = output_tokens / total_tokens
        allocated_output = int(max_total * ratio)
        allocated_input = max_total - allocated_output

        # Ensure output gets at least minimum
        if allocated_output < min_output_tokens:
            allocated_output = min_output_tokens
            allocated_input = max_total - allocated_output

    # Truncate at token level (not character level) to avoid corruption
    truncated_method = method
    truncated_test = test

    if input_tokens > allocated_input:
        # Truncate to allocated_input tokens
        truncated_input_ids = input_ids[:allocated_input]
        truncated_method = tokenizer.decode(truncated_input_ids, skip_special_tokens=True)

    if output_tokens > allocated_output:
        # Truncate to allocated_output tokens
        truncated_output_ids = output_ids[:allocated_output]
        truncated_test = tokenizer.decode(truncated_output_ids, skip_special_tokens=True)

    # Recalculate stats after truncation
    final_input_tokens = len(tokenizer.encode(truncated_method, add_special_tokens=False))
    final_output_tokens = len(tokenizer.encode(truncated_test, add_special_tokens=False))

    stats = {
        'input_tokens': final_input_tokens,
        'output_tokens': final_output_tokens,
        'total_tokens': final_input_tokens + final_output_tokens
    }

    return True, truncated_method, truncated_test, stats

def calculate_chat_template_overhead(tokenizer) -> int:
    """
    Calculate the token overhead of the chat template.

    The chat template adds special tokens, system message, and instruction text
    around the method and test. We need to account for this when filtering to
    ensure final formatted text doesn't exceed MAX_TOTAL_TOKENS.
    """
    # Create a sample with empty placeholders to measure template overhead
    messages = [
        {"role": "system", "content": "You are a precise Java unit-test generator using JUnit 5."},
        {"role": "user", "content": """Generate a complete JUnit test method for the focal method below.

Requirements:
- Use @Test annotation
- Test method name should describe what is being tested (e.g., testMethodName_Scenario_ExpectedBehavior)
- Include necessary setup/initialization (objects, test data, mocks)
- Test normal cases, edge cases, and error conditions where applicable
- Use appropriate JUnit assertions:
  * assertEquals, assertNotEquals for value comparison
  * assertTrue, assertFalse for boolean conditions
  * assertNull, assertNotNull for null checks
  * assertThrows, assertDoesNotThrow for exception handling
  * assertArrayEquals for array comparison
- For simple methods (getters/setters/utilities): write focused, direct tests
- For complex methods (business logic/algorithms): test multiple scenarios and branches
- Include edge cases: nulls, empty collections, boundary values, exceptions
- No comments in code

Focal Method:
"""},
        {"role": "assistant", "content": ""}
    ]
    template_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return count_tokens(tokenizer, template_text)

def passes_token_filter(tokenizer, method: str, test: str, max_total: int, min_output_ratio: float) -> Tuple[bool, str, str, Dict[str, int]]:
    """
    Check if sample passes token length requirements using proportional truncation.

    Instead of rigid per-side caps, this uses proportional allocation with
    a minimum guarantee for output tokens.

    Returns:
        (passes, truncated_method, truncated_test, stats)
    """
    return proportional_truncate(tokenizer, method, test, max_total, min_output_ratio)

def compute_hash(text: str) -> str:
    """Compute stable hash for deduplication."""
    return hashlib.md5(text.encode('utf-8')).hexdigest()

def compute_pair_hash(method: str, test: str) -> str:
    """Compute hash of (method, test) pair."""
    return compute_hash(method + "|||" + test)

def deterministic_split_key(method: str, train_frac: float, val_frac: float) -> float:
    """
    Return a deterministic float [0, 1) for three-way splitting.

    Args:
        method: The method code to hash
        train_frac: Unused, kept for backward compatibility
        val_frac: Unused, kept for backward compatibility

    Returns:
        Float [0, 1) representing the split bucket (full 128-bit resolution)
    """
    h = compute_hash(method)
    # Use full 128-bit hash for higher resolution (avoids coarse bucketing)
    return int(h, 16) / float(16**32)

def create_text_field(method: str, test: str) -> str:
    """Create the formatted text field for training (legacy flat format)."""
    return INSTRUCTION_TEMPLATE.format(
        method_source=method,
        test_source=test
    )

def create_text_field_chat(tokenizer, method: str, test: str) -> str:
    """
    Create chat-formatted text field using tokenizer.apply_chat_template().

    This uses the official Llama-3.x chat format with proper special tokens,
    including system role for full alignment with Llama 3.2 chat schema.
    """
    user_message = f"""Generate a complete JUnit test method for the focal method below.

Requirements:
- Use @Test annotation
- Test method name should describe what is being tested (e.g., testMethodName_Scenario_ExpectedBehavior)
- Include necessary setup/initialization (objects, test data, mocks)
- Test normal cases, edge cases, and error conditions where applicable
- Use appropriate JUnit assertions:
  * assertEquals, assertNotEquals for value comparison
  * assertTrue, assertFalse for boolean conditions
  * assertNull, assertNotNull for null checks
  * assertThrows, assertDoesNotThrow for exception handling
  * assertArrayEquals for array comparison
- For simple methods (getters/setters/utilities): write focused, direct tests
- For complex methods (business logic/algorithms): test multiple scenarios and branches
- Include edge cases: nulls, empty collections, boundary values, exceptions
- No comments in code

Focal Method:
{method}"""

    messages = [
        {"role": "system", "content": "You are a precise Java unit-test generator using JUnit 5."},
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": test}
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

def curate_dataset(
    methods_path: str,
    tests_path: str,
    formatter_path: str = None,
    enable_dedup: bool = True
) -> Tuple[List[Dict], Dict]:
    """Main curation pipeline."""

    print("=" * 80)
    print("LOADING TOKENIZER")
    print("=" * 80)

    # Try loading from HF, fallback to local checkpoint if auth fails
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        print(f"✓ Loaded tokenizer from HF: {MODEL_NAME}")
    except Exception as e:
        print(f"⚠️  Could not load from HF: {e}")
        print("Trying local checkpoint...")
        local_path = "/workspace/finetuning/results/checkpoint-1270"
        tokenizer = AutoTokenizer.from_pretrained(local_path)
        print(f"✓ Loaded tokenizer from local checkpoint: {local_path}")

    print("\n" + "=" * 80)
    print("READING INPUT FILES")
    print("=" * 80)

    with open(methods_path, 'r', encoding='utf-8') as f_methods:
        methods = [line.rstrip('\n') for line in f_methods]

    with open(tests_path, 'r', encoding='utf-8') as f_tests:
        tests = [line.rstrip('\n') for line in f_tests]

    print(f"✓ Read {len(methods):,} methods")
    print(f"✓ Read {len(tests):,} tests")

    if len(methods) != len(tests):
        raise ValueError(f"Mismatch: {len(methods)} methods vs {len(tests)} tests")

    # Calculate chat template overhead
    template_overhead = calculate_chat_template_overhead(tokenizer)
    # Subtract overhead from max tokens to ensure final formatted text fits
    available_tokens = MAX_TOTAL_TOKENS - template_overhead

    print("\n" + "=" * 80)
    print("CURATION PIPELINE")
    print("=" * 80)
    print(f"Token budget:")
    print(f"  - Max total (with template): ≤{MAX_TOTAL_TOKENS} tokens")
    print(f"  - Chat template overhead: {template_overhead} tokens")
    print(f"  - Available for method+test: {available_tokens} tokens")
    print(f"  - Min output ratio: {MIN_OUTPUT_RATIO*100:.0f}%")
    print(f"  - Using chat template format (Llama-3.x)")
    print()

    stats = {
        'total_pairs': len(methods),
        'no_test_annotation': 0,
        'no_assertion': 0,
        'token_filter_rejected': 0,
        'duplicates': 0,
        'kept': 0,
        'train': 0,
        'validation': 0,
        'test': 0
    }

    token_stats = {
        'input_tokens': [],
        'output_tokens': [],
        'total_tokens': []
    }

    curated = []
    seen_hashes = set()

    # Use tqdm for progress bar
    for method, test in tqdm(zip(methods, tests), total=len(methods), desc="Processing pairs"):
        # Filter: must have @Test and assert
        if not has_test_annotation(test):
            stats['no_test_annotation'] += 1
            continue

        if not has_assertion(test):
            stats['no_assertion'] += 1
            continue

        # Canonicalize
        method_clean = canonicalize(method, formatter_path)
        test_clean = canonicalize(test, formatter_path)

        # Token filter with proportional truncation (accounting for template overhead)
        passes, method_final, test_final, token_info = passes_token_filter(
            tokenizer, method_clean, test_clean, available_tokens, MIN_OUTPUT_RATIO
        )
        if not passes:
            stats['token_filter_rejected'] += 1
            continue

        # Deduplication
        if enable_dedup:
            pair_hash = compute_pair_hash(method_final, test_final)
            if pair_hash in seen_hashes:
                stats['duplicates'] += 1
                continue
            seen_hashes.add(pair_hash)

        # Create formatted text fields (both formats for ablation studies)
        text_chat = create_text_field_chat(tokenizer, method_final, test_final)
        text_flat = create_text_field(method_final, test_final)

        # Add to dataset with both formats
        curated.append({
            'input': method_final,
            'output': test_final,
            'text': text_chat,  # Primary format for training
            'text_chat': text_chat,
            'text_flat': text_flat
        })

        # Track token stats
        token_stats['input_tokens'].append(token_info['input_tokens'])
        token_stats['output_tokens'].append(token_info['output_tokens'])
        token_stats['total_tokens'].append(token_info['total_tokens'])

    stats['kept'] = len(curated)

    print(f"\n✓ Curation complete: {stats['kept']:,} / {stats['total_pairs']:,} pairs kept")

    return curated, stats, token_stats

def split_and_save(curated: List[Dict], out_dir: str, stats: Dict, token_stats: Dict,
                   train_frac: float, val_frac: float):
    """Split into train/validation/test and save to disk."""

    # Guard against empty dataset
    if not curated:
        raise RuntimeError(
            "After filtering, no samples remained. Loosen the token limits or filters."
        )

    # Validate fractions
    if train_frac + val_frac >= 1.0:
        raise ValueError(
            f"train_frac ({train_frac}) + val_frac ({val_frac}) must be < 1.0. "
            f"Got {train_frac + val_frac:.2f}"
        )

    test_frac = 1.0 - train_frac - val_frac

    print("\n" + "=" * 80)
    print(f"TRAIN/VAL/TEST SPLIT ({train_frac*100:.0f}%/{val_frac*100:.0f}%/{test_frac*100:.0f}% deterministic)")
    print("=" * 80)

    train_data = []
    val_data = []
    test_data = []

    for sample in curated:
        split_key = deterministic_split_key(sample['input'], train_frac, val_frac)

        if split_key < train_frac:
            train_data.append(sample)
        elif split_key < train_frac + val_frac:
            val_data.append(sample)
        else:
            test_data.append(sample)

    stats['train'] = len(train_data)
    stats['validation'] = len(val_data)
    stats['test'] = len(test_data)

    print(f"✓ Train: {len(train_data):,} samples ({len(train_data)/len(curated)*100:.1f}%)")
    print(f"✓ Validation: {len(val_data):,} samples ({len(val_data)/len(curated)*100:.1f}%)")
    print(f"✓ Test: {len(test_data):,} samples ({len(test_data)/len(curated)*100:.1f}%)")

    # Helper function to safely create Dataset from split
    def to_hf(split_data: List[Dict]) -> Dataset:
        """Convert split to HF Dataset, handling empty splits gracefully."""
        if not split_data:
            return Dataset.from_dict({
                'input': [], 'output': [], 'text': [],
                'text_chat': [], 'text_flat': []
            })
        keys = split_data[0].keys()
        return Dataset.from_dict({k: [d[k] for d in split_data] for k in keys})

    # Create DatasetDict with three splits
    dataset_dict = DatasetDict({
        'train': to_hf(train_data),
        'validation': to_hf(val_data),
        'test': to_hf(test_data)
    })

    # Save
    print("\n" + "=" * 80)
    print(f"SAVING TO: {out_dir}")
    print("=" * 80)

    os.makedirs(out_dir, exist_ok=True)
    dataset_dict.save_to_disk(out_dir)
    print(f"✓ Saved DatasetDict to {out_dir}")

    # Save stats
    stats_path = os.path.join(out_dir, 'curation_stats.json')

    # Compute token statistics
    import numpy as np
    token_summary = {}
    for key in ['input_tokens', 'output_tokens', 'total_tokens']:
        arr = np.array(token_stats[key])
        token_summary[key] = {
            'mean': float(np.mean(arr)),
            'median': float(np.median(arr)),
            'min': int(np.min(arr)),
            'max': int(np.max(arr)),
            'p95': float(np.percentile(arr, 95))
        }

    stats['token_statistics'] = token_summary

    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    print(f"✓ Saved stats to {stats_path}")

    # Save detailed token statistics CSV for plotting
    csv_path = os.path.join(out_dir, 'token_statistics.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'input_tokens', 'output_tokens', 'total_tokens', 'output_ratio'])
        for i, (inp, out, total) in enumerate(zip(token_stats['input_tokens'],
                                                    token_stats['output_tokens'],
                                                    token_stats['total_tokens'])):
            output_ratio = out / total if total > 0 else 0
            writer.writerow([i, inp, out, total, f"{output_ratio:.4f}"])
    print(f"✓ Saved token statistics CSV to {csv_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("CURATION SUMMARY")
    print("=" * 80)
    print(f"Total input pairs: {stats['total_pairs']:,}")
    print(f"Filtered out:")
    print(f"  - No @Test annotation: {stats['no_test_annotation']:,}")
    print(f"  - No assertions: {stats['no_assertion']:,}")
    print(f"  - Token filter rejected: {stats['token_filter_rejected']:,}")
    print(f"  - Duplicates: {stats['duplicates']:,}")
    print(f"\nKept: {stats['kept']:,} ({stats['kept']/stats['total_pairs']*100:.1f}%)")
    print(f"  - Train: {stats['train']:,}")
    print(f"  - Validation: {stats['validation']:,}")
    print(f"  - Test: {stats['test']:,}")

    print("\nToken Statistics:")
    for key in ['input_tokens', 'output_tokens', 'total_tokens']:
        s = token_summary[key]
        print(f"  {key}:")
        print(f"    Mean: {s['mean']:.0f} | Median: {s['median']:.0f} | Max: {s['max']} | P95: {s['p95']:.0f}")

    print("\n" + "=" * 80)
    print("✓ DATASET READY FOR TRAINING!")
    print("=" * 80)
    print(f"\nTo use with TRL SFTTrainer:")
    print(f'  dataset = load_from_disk("{out_dir}")')
    print(f'  trainer = SFTTrainer(')
    print(f'      train_dataset=dataset["train"],')
    print(f'      eval_dataset=dataset["validation"],')
    print(f'      dataset_text_field="text"  # Uses chat format by default')
    print(f'  )')
    print(f'\nFor ablation studies:')
    print(f'  - Use dataset_text_field="text_chat" for chat format (default)')
    print(f'  - Use dataset_text_field="text_flat" for legacy flat format')
    print(f'\nToken statistics CSV available at: {csv_path}')

def main():
    parser = argparse.ArgumentParser(
        description="Optimized dataset curation for Llama-3.2-3B-Instruct fine-tuning"
    )
    parser.add_argument('--input_methods', required=True, help='Path to input.methods.txt')
    parser.add_argument('--output_tests', required=True, help='Path to output.tests.txt')
    parser.add_argument('--out_dir', required=True, help='Output directory for curated dataset')
    parser.add_argument('--google_java_format', default=None, help='Path to google-java-format.jar (optional)')
    parser.add_argument('--no_dedup', action='store_true', help='Disable deduplication')
    parser.add_argument('--train_frac', type=float, default=0.85, help='Train split fraction (default: 0.85)')
    parser.add_argument('--val_frac', type=float, default=0.05, help='Validation split fraction (default: 0.05)')

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.input_methods):
        raise FileNotFoundError(f"Methods file not found: {args.input_methods}")
    if not os.path.exists(args.output_tests):
        raise FileNotFoundError(f"Tests file not found: {args.output_tests}")

    # Validate split fractions
    if args.train_frac + args.val_frac >= 1.0:
        raise ValueError(
            f"--train_frac ({args.train_frac}) + --val_frac ({args.val_frac}) must be < 1.0"
        )
    if args.train_frac <= 0 or args.val_frac < 0:
        raise ValueError("Split fractions must be positive")

    # Run curation
    curated, stats, token_stats = curate_dataset(
        args.input_methods,
        args.output_tests,
        formatter_path=args.google_java_format,
        enable_dedup=not args.no_dedup
    )

    # Split and save
    split_and_save(curated, args.out_dir, stats, token_stats, args.train_frac, args.val_frac)

if __name__ == '__main__':
    main()
