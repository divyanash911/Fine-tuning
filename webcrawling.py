import re
import time
import mwclient
import mwparserfromhell
import os

PROCESSED_FILE = "processed_pages.txt"
page_titles = set()
if os.path.exists(PROCESSED_FILE):
    with open(PROCESSED_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            page_titles.add(line.strip())

site = mwclient.Site('as.wikipedia.org', scheme='https')
OUTPUT_DIR = "assamese_wiki_corpus"
MASTER_FILE = "corpus_all.txt"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_text(wikitext):
    wikicode = mwparserfromhell.parse(wikitext)
    plain_text = wikicode.strip_code()
    allowed_chars_re = re.compile(r'[^\u0980-\u09FF\s\.,;:!?"\'\-\(\)\d]+')
    cleaned_text = allowed_chars_re.sub('', plain_text)
    return cleaned_text.strip()

def safe_filename(title):
    filename = re.sub(r'[\\/*?:"<>|]', '_', title)
    return filename[:150] + ".txt"

def save_page_text(title, text):
    filename = safe_filename(title)
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    return path

def append_to_master(title, text):
    with open(MASTER_FILE, 'a', encoding='utf-8') as f:
        f.write(f"=== {title} ===\n")
        f.write(text)
        f.write("\n\n")

def mark_page_processed(title):
    with open(PROCESSED_FILE, 'a', encoding='utf-8') as f:
        f.write(title + "\n")

page_titles = set()
MAX_RETRIES = 3

for page in site.allpages(namespace=0):
    if page.base_title in page_titles:
        continue
    retries = 0
    while retries < MAX_RETRIES:
        try:
            if page.redirect:
                page = page.resolve_redirect()
                if page.base_title in page_titles:
                    break

            raw_text = page.text()
            cleaned_text = clean_text(raw_text)

            if len(cleaned_text) < 50:
                print(f"Skipping short page: {page.base_title}")
                break
            page_titles.add(page.base_title)
            mark_page_processed(page.base_title)

            saved_path = save_page_text(page.base_title, cleaned_text)
            append_to_master(page.base_title, cleaned_text)
            print(f"Saved: {page.base_title} -> {saved_path}")
            time.sleep(0.1)
            break

        except Exception as e:
            retries += 1
            print(f"Error on page '{page.name}', retry {retries}/{MAX_RETRIES}: {e}")
            time.sleep(2 ** retries)
    else:
        print(f"Failed to fetch page '{page.name}' after {MAX_RETRIES} retries, skipping.")
