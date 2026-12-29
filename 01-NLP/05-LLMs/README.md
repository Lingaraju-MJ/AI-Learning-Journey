# LLMs

The transformer boxes are in `../04-Transformers/`. This folder is what people built on top of that.

This week I am on 6.4, History of LLMs.

https://www.youtube.com/watch?v=8fX3rOjTloc

## Timeline

I already walked most of the old path.

1. NLTK: split and clean the text
2. Bag of Words and TF-IDF: words as counts
3. Word2Vec: words as nearby numbers
4. Transformer: each word looks at the others
5. LLM: a big transformer that guesses text

Example: `examples/01_timeline.py`

## Two jobs

A later model still does one of two jobs.

Next word: `it saw` -> `dog`. It can only look at words already written.

Fill blank: `it [mask] dog` -> `saw`. It can look left and right.

I already tried both in `../04-Transformers/examples/18_fill_blank.py` and `19_tiny_model.py`.

Example: `examples/02_two_jobs.py`

## What I understood

An LLM is still a transformer. The jump is size, and guessing text instead of only mixing word vectors.

## Next

6.5 Intro to Large Language Models. Then 6.6 Inside LLMs.
