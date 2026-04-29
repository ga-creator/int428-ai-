from data_handler import query_titanic

tests = [
    "how many women survived titanic",
    "how many men survived titanic",
    "how many women died on titanic",
    "more women survived than men on titanic"
]

for t in tests:
    result, info = query_titanic(t)
    print(f"{t} → {result}, {info}")

