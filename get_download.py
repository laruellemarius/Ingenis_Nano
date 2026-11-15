import os
from datasets import load_dataset

dataset = load_dataset("agentlans/li2017dailydialog", split="train")

output_lines = []

for row in dataset:
    # Find whichever column holds the list of dialogue turns
    utterances = next(
        (v for v in row.values() if isinstance(v, list)),
        None
    )

    if not utterances:
        continue

    for i, item in enumerate(utterances):
        if isinstance(item, dict):
            text = item.get("content") or item.get("value") or item.get("text") or str(item)
        else:
            text = str(item)

        clean_text = text.strip()
        if clean_text:
            speaker = "User" if i % 2 == 0 else "Ingenis"
            output_lines.append(f"{speaker}: {clean_text}")

    output_lines.append("")

os.makedirs(os.path.join("src", "data"), exist_ok=True)
output_path = os.path.join("src", "data", "corpus.txt")

with open(output_path, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

print(f"Saved {len(output_lines)} lines to {output_path}!")
