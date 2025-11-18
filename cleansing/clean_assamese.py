#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Basic cleaning for corpora:
 - Unicode normalization (NFKC)
 - Remove <script>...</script>, <style>...</style> and HTML comments
 - Remove HTML tags
 - Unescape HTML entities
 - Remove URLs and emails
 - Remove control characters
 - Collapse repeated whitespace to single space
 - Strip leading/trailing whitespace
"""
import re
import unicodedata
import html
from tqdm import tqdm

INPUT_FILE = "../assamese/sangraha_asm_Beng.txt"
OUTPUT_FILE = "../assamese/sangraha_cleaned.txt"

RE_SCRIPT = re.compile(r"(?is)<script.*?>.*?</script>")
RE_STYLE = re.compile(r"(?is)<style.*?>.*?</style>")
RE_COMMENT = re.compile(r"(?s)<!--.*?-->")
RE_TAG = re.compile(r"<[^>]+>")                        
RE_URL = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
RE_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")      
RE_MULTISPACE = re.compile(r"\s+", re.UNICODE)

def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text)

def strip_html_and_noise(text: str) -> str:
    text = RE_SCRIPT.sub(" ", text)
    text = RE_STYLE.sub(" ", text)
    text = RE_COMMENT.sub(" ", text)
    text = RE_URL.sub(" ", text)
    text = RE_EMAIL.sub(" ", text)
    text = RE_TAG.sub(" ", text)
    text = html.unescape(text)
    text = RE_CONTROL.sub(" ", text)
    text = RE_MULTISPACE.sub(" ", text)
    return text.strip()

def clean_file(input_path: str, output_path: str):
    total_in = 0
    total_out = 0
    with open(input_path, "r", encoding="utf-8", errors="replace") as infile, \
         open(output_path, "w", encoding="utf-8") as outfile:

        for line in tqdm(infile, desc="Cleaning lines", unit=" lines"):
            total_in += 1
            line = line.rstrip("\n\r")
            if not line:
                continue
            line = normalize_text(line)
            line = strip_html_and_noise(line)
            if not line:
                continue
            outfile.write(line + "\n")
            total_out += 1
    print(f"Done. Input lines: {total_in:,}, Output lines: {total_out:,}")
    print(f"Saved cleaned file to: {output_path}")

if __name__ == "__main__":
    clean_file(INPUT_FILE, OUTPUT_FILE)
