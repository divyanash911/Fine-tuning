file1 = "assamese.txt"
file2 = "corpus_all.txt"
output = "combined_corpus.txt"

with open(output, "w", encoding="utf-8") as outfile:
    for fname in [file1, file2]:
        with open(fname, "r", encoding="utf-8") as infile:
            for line in infile:
                outfile.write(line)

print(f"Combined corpus saved to {output}")
