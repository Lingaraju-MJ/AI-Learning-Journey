# a blank in the middle can look left and right.
# if I am only guessing the next word, I cannot look right yet.

text = "it [mask] dog"
words = text.split()

print("text:", text)
print("words:", words)

print("\nfill blank can see:")
print(" left: it")
print(" right: dog")

print("\nnext word at this spot can see:")
print(" left: it")
print(" right: not yet")

left = [1.0, 0.0]
right = [0.0, 1.0]
mixed = []
for i in range(len(left)):
    mixed.append((left[i] + right[i]) / 2)

print("\nmask mix:", mixed)
print("it used both sides. next-word cannot do that.")
