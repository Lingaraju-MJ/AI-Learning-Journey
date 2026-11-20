import math

# one walk: text -> ids -> vectors -> mix -> next word

text = "it saw"
words = text.split()

vocab = ["it", "saw", "dog"]
table = [
    [1.0, 0.0],
    [0.5, 0.0],
    [0.0, 1.0],
]

ids = []
for w in words:
    for i in range(len(vocab)):
        if vocab[i] == w:
            ids.append(i)

print("text:", text)
print("ids:", ids)

# last word looks at words so far. same idea as file 13.
query = [0.0, 1.0]
keys = [
    [0.2, 0.0],
    [0.0, 1.0],
]
values = [
    [0.1, 0.1],
    [0.0, 0.8],
]

raw = []
for k in keys:
    total = 0
    for i in range(len(query)):
        total = total + query[i] * k[i]
    raw.append(total)

biggest = max(raw)
exps = []
for s in raw:
    exps.append(math.exp(s - biggest))
total = 0
for e in exps:
    total = total + e
weights = []
for e in exps:
    weights.append(e / total)

mixed = [0.0, 0.0]
for i in range(len(values)):
    mixed[0] = mixed[0] + weights[i] * values[i][0]
    mixed[1] = mixed[1] + weights[i] * values[i][1]

print("mix:", [round(n, 2) for n in mixed])

scores = []
for row in table:
    total = 0
    for i in range(len(mixed)):
        total = total + mixed[i] * row[i]
    scores.append(total)

biggest = max(scores)
exps = []
for s in scores:
    exps.append(math.exp(s - biggest))
total = 0
for e in exps:
    total = total + e

probs = []
for e in exps:
    probs.append(e / total)

print("\nnext word probs:")
for i in range(len(vocab)):
    print(vocab[i], round(probs[i], 2))

guess = vocab[0]
best = probs[0]
for i in range(len(vocab)):
    if probs[i] > best:
        best = probs[i]
        guess = vocab[i]

print("guess:", guess)
