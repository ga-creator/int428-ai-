test_cases = [
    ("2+2=4", True),
    ("2+2=5", False),
    ("The Earth is flat", False),
    ("Water is H2O", True),
    ("Humans use only 10% of brain", False),
]

from verdict import check_claim

correct = 0

for claim, expected in test_cases:
    result = check_claim(claim)
    pred = result.verdict == 'TRUE'
    if pred == expected:
        correct += 1
    print(f"{claim} → {result.verdict}")

print(f"\nAccuracy: {correct}/{len(test_cases)}")