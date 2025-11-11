# fix_metadata.py
with open('tts_dataset/metadata.csv', 'r', encoding='utf-8') as f:
    lines = f.readlines()

with open('tts_dataset/metadata.csv', 'w', encoding='utf-8') as f:
    for line in lines:
        parts = line.strip().split('|')
        if len(parts) == 2:
            # Convert: filename|text -> filename|text|text
            f.write(f"{parts[0]}|{parts[1]}|{parts[1]}\n")
        else:
            f.write(line)

print("✅ Metadata converted to 3-column format")