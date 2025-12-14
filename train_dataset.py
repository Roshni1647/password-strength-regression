import random
import math
import string
import csv
import os
from faker import Faker
from sklearn.model_selection import train_test_split  # for stratified splitting

fake = Faker()

# Character pools
LOWER = string.ascii_lowercase
UPPER = string.ascii_uppercase
DIGITS = string.digits
SYMBOLS = "!@#$%^&*()-_=+[]{};:,<.>/?|\\"
SPACE = " "
ALL_CHARS = LOWER + UPPER + DIGITS + SYMBOLS + SPACE

# Safe words list
SAFE_WORDS = [
    "apple", "banana", "sunshine", "flower", "happy", "butterfly",
    "music", "dream", "future", "light", "book", "river", "forest",
    "pencil", "mountain", "hope", "planet", "school", "ocean", "peace",
    "mirror", "rainbow", "energy", "smile", "sparkle"
]

# Shannon entropy
def shannon_entropy(password):
    if not password:
        return 0
    probs = [password.count(c) / len(password) for c in set(password)]
    return -sum(p * math.log2(p) for p in probs)

# Caesar cipher function
def caesar_cipher(text, shift=3):
    result = ""
    for char in text:
        if char in string.ascii_lowercase:
            result += chr((ord(char) - 97 + shift) % 26 + 97)
        elif char in string.ascii_uppercase:
            result += chr((ord(char) - 65 + shift) % 26 + 65)
        elif char in string.digits:
            result += chr((ord(char) - 48 + shift) % 10 + 48)
        else:
            result += char  # keep spaces and symbols unchanged
    return result

# Password generator
def generate_password(strength_type):
    if strength_type == "weak":
        word = random.choice(SAFE_WORDS)
        pattern = random.choice([
            word,
            word[:3] + str(random.randint(1, 9)),
            word.capitalize()
        ])
        return pattern

    elif strength_type == "medium":
        word = random.choice(SAFE_WORDS)
        num = str(random.randint(10, 99))
        sym = random.choice(SYMBOLS)
        pattern = random.choice([
            word + num,
            sym + word.capitalize(),
            word + " " + sym + num
        ])
        return pattern

    else:  # strong
        word1 = random.choice(SAFE_WORDS)
        word2 = random.choice(SAFE_WORDS)
        sym = random.choice(SYMBOLS)
        num = str(random.randint(100, 999))
        pattern = random.choice([
            word1.capitalize() + sym + word2 + num,
            sym + word1 + " " + word2.capitalize() + num,
            word1 + num + sym + word2
        ])
        return pattern

# Strength score
def compute_strength_score(pwd):
    length = len(pwd)
    entropy = shannon_entropy(pwd)
    score = 0

    if any(c.isupper() for c in pwd): score += 2
    if any(c.islower() for c in pwd): score += 2
    if any(c.isdigit() for c in pwd): score += 2
    if any(c in SYMBOLS for c in pwd): score += 2
    if " " in pwd: score += 1

    # entropy bonus
    score += min(entropy / 2, 3)
    return round(min(score, 10), 2)

# Username generator
def generate_username():
    base = fake.user_name()
    return base.replace(".", "_").lower()

# Create dataset as list of rows (not writing yet)
def create_balanced_dataset(per_class=200):
    data = []
    categories = ["weak", "medium", "strong"]

    for label in categories:
        for _ in range(per_class):
            username = generate_username()
            pwd = generate_password(label)
            entropy = round(shannon_entropy(pwd), 2)
            score = compute_strength_score(pwd)

            features = {
                "length": len(pwd),
                "uppercase": sum(c.isupper() for c in pwd),
                "lowercase": sum(c.islower() for c in pwd),
                "digits": sum(c.isdigit() for c in pwd),
                "symbols": sum(c in SYMBOLS for c in pwd),
                "spaces": pwd.count(" "),
            }

            row = [
                username, pwd, features["length"], features["uppercase"],
                features["lowercase"], features["digits"], features["symbols"],
                features["spaces"], entropy, label, score
            ]
            data.append(row)

    return data

# Split & save
def split_and_save_dataset(per_class=200):
    data = create_balanced_dataset(per_class)
    headers = [
        "username", "password", "length", "uppercase", "lowercase",
        "digits", "symbols", "spaces", "entropy", "strength_label", "strength_score"
    ]

    # Split by strength_label (stratified)
    labels = [row[9] for row in data]
    train, test = train_test_split(data, test_size=0.2, stratify=labels, random_state=42)

    # Apply Caesar cipher to test passwords
    test_caesar = []
    for row in test:
        caesar_pwd = caesar_cipher(row[1], shift=3)
        new_row = row.copy()
        new_row[1] = caesar_pwd
        test_caesar.append(new_row)

    # Save files
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    train_file = os.path.join(desktop, "train_dataset.csv")
    test_file = os.path.join(desktop, "test_dataset_caesar.csv")

    with open(train_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(train)

    with open(test_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(test_caesar)

    print(f" Training dataset saved at: {train_file}")
    print(f" Caesar cipher Testing dataset saved at: {test_file}")

# Run
split_and_save_dataset(per_class=200)
