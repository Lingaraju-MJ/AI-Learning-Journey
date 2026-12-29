# the path I already walked, in order.

steps = [
    "NLTK: split and clean the text",
    "Bag of Words and TF-IDF: words as counts",
    "Word2Vec: words as nearby numbers",
    "Transformer: each word looks at the others",
    "LLM: a big transformer that guesses text",
]

print("how I got here:")
for i in range(len(steps)):
    print(i + 1, steps[i])
