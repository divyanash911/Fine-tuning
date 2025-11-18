import os

def extract_gb(input_path, output_path, gb_size=1.1):
	bytes_to_read = int(gb_size * 1024 * 1024 * 1024)
	read_bytes = 0
	with open(input_path, 'rb') as infile, open(output_path, 'wb') as outfile:
		for chunk in iter(lambda: infile.read(1024 * 1024), b''):
			if read_bytes + len(chunk) > bytes_to_read:
				chunk = chunk[:bytes_to_read - read_bytes]
			outfile.write(chunk)
			read_bytes += len(chunk)
			if read_bytes >= bytes_to_read:
				break
	print(f"Extracted {read_bytes / (1024*1024*1024):.2f} GB to {output_path}")

if __name__ == "__main__":
	input_file = "english_c4.txt"
	output_file = "english_c4_1.1gb.txt"
	extract_gb(input_file, output_file, gb_size=1.1)
