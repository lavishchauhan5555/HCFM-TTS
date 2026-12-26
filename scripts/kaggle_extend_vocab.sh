#!/usr/bin/env bash
set -euo pipefail

# Expand the project vocabulary from transcript characters in the six Kaggle
# language datasets. This script only reads raw.arrow files and writes a vocab
# plus an audit report; it does not prepare audio, calibrate, train, or upload.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
BASE_VOCAB="${BASE_VOCAB:-$PROJECT_ROOT/src/vocab_full_ipa.txt}"
OUTPUT_BUNDLE="${OUTPUT_BUNDLE:-/kaggle/working/stage2_bundle}"
VOCAB_FILENAME="${VOCAB_FILENAME:-vocab_multilingual.txt}"
LANGUAGE_FILTER="${LANGUAGE_FILTER:-}"
TEXT_COLUMN="${TEXT_COLUMN:-}"

"$PYTHON" - "$BASE_VOCAB" "$OUTPUT_BUNDLE" "$VOCAB_FILENAME" "$LANGUAGE_FILTER" "$TEXT_COLUMN" <<'PY'
from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

try:
    from datasets import Dataset
except ImportError as exc:
    raise SystemExit("Install the Hugging Face datasets package before running this vocabulary-only script.") from exc

base_path = Path(sys.argv[1])
output_bundle = Path(sys.argv[2])
vocab_filename = sys.argv[3]
language_filter = sys.argv[4].strip().lower()
requested_text_column = sys.argv[5].strip()

input_roots = [
    Path("/kaggle/input/datasets/lavishchauhan5555/indicvoices-r-f5tts"),
    Path("/kaggle/input/datasets/lavishchauhan5555/vaani-tribal-f5tts"),
]
folder_to_language_id = {
    "bodo": "bd",
    "manipuri": "mn",
    "santali": "st",
    "chakma": "ck",
    "garo": "gr",
    "nagamese": "ng",
}
language_to_folder = {code: folder for folder, code in folder_to_language_id.items()}
if language_filter and language_filter not in language_to_folder:
    raise SystemExit(f"Unknown LANGUAGE_FILTER={language_filter!r}; use one of {sorted(language_to_folder)}.")

missing_roots = [str(root) for root in input_roots if not root.is_dir()]
if missing_roots:
    raise SystemExit("Kaggle input root(s) not found:\n  " + "\n  ".join(missing_roots))
raw_files = sorted(path for root in input_roots for path in root.rglob("raw.arrow"))
if not raw_files:
    raise SystemExit("No raw.arrow files found under the configured Kaggle input roots.")

selected = []
found_languages = set()
for path in raw_files:
    language = folder_to_language_id.get(path.parent.name.lower())
    print(f"raw.arrow: {path} | language: {language or 'unknown'}")
    if language is None:
        continue
    if language_filter and language != language_filter:
        continue
    selected.append((language, path))
    found_languages.add(language)

required_languages = {language_filter} if language_filter else set(folder_to_language_id.values())
missing_languages = required_languages - found_languages
if missing_languages:
    raise SystemExit(f"Missing language raw.arrow folders: {sorted(missing_languages)}")

base_tokens = base_path.read_text(encoding="utf-8-sig").splitlines()
if not base_tokens or any(token == "" for token in base_tokens):
    raise SystemExit(f"Base vocabulary is empty or contains blank tokens: {base_path}")
if len(base_tokens) != len(set(base_tokens)):
    raise SystemExit(f"Base vocabulary contains duplicate tokens: {base_path}")

tokens = list(base_tokens)
known = set(tokens)
added = []
rows_by_language = Counter()
characters_by_language = {code: set() for code in required_languages}
rows_total = 0
text_candidates = ("text", "transcription", "transcript", "sentence", "normalized_text")

for language, arrow_path in selected:
    dataset = Dataset.from_file(str(arrow_path))
    columns = list(dataset.column_names)
    if requested_text_column:
        text_column = requested_text_column
    else:
        text_column = next((name for name in text_candidates if name in columns), None)
    if text_column is None or text_column not in columns:
        raise SystemExit(
            f"No transcript column found in {arrow_path}. Columns: {columns}. "
            "Set TEXT_COLUMN to the correct column name."
        )
    print(f"Reading {len(dataset)} transcript rows from {arrow_path} [{text_column}]")
    for row_number, row in enumerate(dataset, start=1):
        text = row.get(text_column)
        if not isinstance(text, str) or not text.strip():
            raise SystemExit(f"Empty/non-text transcript in {arrow_path}, row {row_number}.")
        # Match the project's text frontend: NFKC normalization and collapsed whitespace.
        normalized = " ".join(unicodedata.normalize("NFKC", text).split())
        rows_total += 1
        rows_by_language[language] += 1
        for character in normalized:
            characters_by_language[language].add(character)
            if character not in known:
                known.add(character)
                tokens.append(character)
                added.append(character)

output_bundle.mkdir(parents=True, exist_ok=True)
vocab_path = output_bundle / vocab_filename
vocab_path.write_text("\n".join(tokens) + "\n", encoding="utf-8")
report = {
    "base_vocab": str(base_path),
    "output_vocab": str(vocab_path),
    "tokenizer_mode": "grapheme / one Unicode code point per input character",
    "language_codes": sorted(required_languages),
    "rows_scanned": rows_total,
    "rows_by_language": dict(sorted(rows_by_language.items())),
    "base_token_count": len(base_tokens),
    "characters_added": len(added),
    "added_characters": [
        {"character": character, "codepoint": f"U+{ord(character):04X}"}
        for character in added
    ],
    "distinct_text_characters_by_language": {
        code: [
            {"character": character, "codepoint": f"U+{ord(character):04X}"}
            for character in sorted(characters, key=ord)
        ]
        for code, characters in sorted(characters_by_language.items())
    },
}
report_path = output_bundle / "vocab_extension_report.json"
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(f"Rows scanned: {rows_total}")
print(f"Languages: {', '.join(sorted(required_languages))}")
print(f"New character tokens appended: {len(added)}")
print(f"Vocabulary: {vocab_path} ({len(tokens)} tokens)")
print(f"Audit report: {report_path}")
PY
