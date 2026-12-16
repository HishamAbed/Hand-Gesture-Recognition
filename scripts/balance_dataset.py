
import csv
import random
from collections import defaultdict, Counter
from pathlib import Path

INPUT_FILE = Path("data/real/gesture_landmarks.csv")
OUTPUT_FILE = Path("data/real/gesture_landmarks_balanced.csv")

TARGET_SAMPLES = 300
random.seed(42)

groups = defaultdict(list)

with INPUT_FILE.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    fieldnames = reader.fieldnames

    for row in reader:
        groups[row["gesture"]].append(row)

if not groups:
    raise ValueError("Dataset is empty!")

balanced_rows = []

for gesture, samples in sorted(groups.items()):
    if len(samples) >= TARGET_SAMPLES:
        selected = random.sample(samples, TARGET_SAMPLES)
    else:
        selected = samples.copy()

        while len(selected) < TARGET_SAMPLES:
            selected.append(random.choice(samples))

    balanced_rows.extend(selected)

random.shuffle(balanced_rows)

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(balanced_rows)

counts = Counter(row["gesture"] for row in balanced_rows)

print("=" * 40)
print("BALANCED DATASET")
print("=" * 40)

for gesture, count in sorted(counts.items()):
    print(f"{gesture}: {count} samples")

print("-" * 40)
print(f"Total samples: {len(balanced_rows)}")
print(f"Number of gestures: {len(counts)}")
print(f"Saved to: {OUTPUT_FILE}")
