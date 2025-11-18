# Multilingual Data Collection and Tokenization

## 📑 Data Sources

- **English**
  - Collected from:
    - [C4 (Colossal Clean Crawled Corpus)](https://huggingface.co/datasets/c4)
    - Wikimedia web scraping dataset

- **Hindi**
  - Collected from:
    - [C4 Dataset](https://huggingface.co/datasets/c4)

- **Assamese**
  - Collected from:
    - Web crawling and scraping (the script has been pushed on github)
    - Sangraha dataset (ai4bharat)

- Please note that the scraping and crawling scripts have been updated on github.
---

## 🧹 Data Cleaning

To ensure high-quality data, the following steps were applied:

- **Hashmap-based cleaning** for faster duplicate checks  
- **De-duplication** across sources  
- **Language Detection using langdetect**
- **Regex-based noise removal** (HTML tags, special symbols, malformed Unicode, etc.)  
- **Heuristic approaches**:
  - Filtering by sentence length  
  - Removing boilerplate text (e.g., headers, footers, navigation)  
  - Language identification for correctness  

-The scripts for data cleaning has been commited on github. (Data cleaning took a lot of time :( )
---

## 🔤 Tokenization

A **parity-aware BPE (Byte Pair Encoding)** tokenizer was implemented to address the imbalance in dataset sizes across languages.  
This ensures fair representation for **English, Hindi, and Assamese**, especially under-resourced languages like Assamese.

---

## 📊 Dataset Statistics

Approximate **whitespace token counts** after preprocessing:

- **English** → 1.5B tokens  
- **Assamese** → 0.3B tokens  
- **Hindi** → 1.2B tokens  

---

## 🚀 Future Work

- ✅ Data collection completed  
- ✅ Cleaning completed  
- 🔜 Train **parity-aware BPE tokenizer** on the cleaned multilingual corpus  
- 🔜 Pretraining of the language model  
- 🔜 Fine-tuning for downstream NLP tasks  

---
