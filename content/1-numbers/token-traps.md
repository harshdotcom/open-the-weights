---
title: Where cutting goes wrong
lead: "Spelling, sums, Hindi, and a strange price: four surprises of language models start in the tokenizer. You measure each of them."
docs: Language Model Tokenizers Introduce Unfairness Between Languages | https://arxiv.org/abs/2305.15425
---
::: strip
```fig h=250 alt="The word river costs one, two, three or five tokens, depending on the space and the capital letters."
t(180, 26, 'one word, four prices', {b:true});
[[[' river'], '1'], [['ri', 'ver'], '2'], [['R', 'i', 'ver'], '3'], [[' R', 'I', 'V', 'E', 'R'], '5']].forEach(([L, n], i) => { const y = 48 + i * 48; tokens(40, y, L, {size:16}); t(320, y + 21, n, {mono:true, size:19, c:i ? 'pos' : 'neg', b:true}); });
```
A space in front, a capital letter, and Minnow sees something else. For the model these are different words.

```fig h=250 alt="The same short sentence in English and in Hindi: 15 and 12 characters, 15 and 32 bytes, 5 and 32 tokens."
t(180, 26, '"Asha is hungry" in two languages', {b:true});
t(16, 56, 'English', {a:'start', c:'sand'}); bars(10, 62, [['characters', 15, 'neg'], ['bytes', 15, 'neg'], ['tokens', 5, 'hot']], {w:170, lw:100, rh:24, max:32});
t(16, 156, 'Hindi', {a:'start', c:'sand'}); bars(10, 162, [['characters', 12, 'neg'], ['bytes', 32, 'neg'], ['tokens', 32, 'pos']], {w:170, lw:100, rh:24, max:32});
```
For Minnow, the Hindi sentence is shorter to read and six times longer to process.
:::

## The space and the capital letter

" river" stood in thousands of stories, so it has its own token. The word "river" without a space in front of it never did.

```python run type
from minnow import tokenizer

tok = tokenizer()
for text in (" river", "river", "River", " 2027", "strawberry"):
    ids = tok.encode(text).ids
    print(f"{text!r:13} {len(ids)} {[tok.decode([i]) for i in ids]}")
```

This has a practical side. The text that you give to a model is called the **prompt**. What happens if your prompt ends with a space?

```python run
from minnow import load, tokenizer, say

m, tok = load(), tokenizer()
print(say(m, tok, "One morning, Asha went to the", 8))
print(say(m, tok, "One morning, Asha went to the ", 8))
```

After a lonely space, " hill" is no longer a good choice: that token brings its own space, and two spaces in a row never stood in a story. The few names that it writes with a separate space, like Zoya, are what remains. Do not end a prompt with a space.

## Spelling and numbers

How many times does the letter r stand in "strawberry"? You look at the letters. The model gets six numbers, and no letter is visible in them. It can only answer if it has learned from texts how that word is spelled.

Numbers have a similar problem. Minnow cuts 2027 into four digits. Other tokenizers make other groups. In every case the model gets pieces, not a quantity, and has to learn what 9.9 and 9.11 mean from examples.

::: idea Let code do letters and digits
Counting letters, exact sums and comparing long numbers are jobs for a program. Large models do better when they may write and run code for this, and so will you.
:::

## Hindi costs more

A computer stores English letters in one byte each. A letter of the Devanagari script needs three. A tokenizer that has seen little Hindi has no joins for these bytes, and falls back to single ones.

::: predict Minnow has read only English. How many tokens does the Hindi sentence need?
```python run
from minnow import tokenizer

tok = tokenizer()
for text in ("Asha is hungry.", "आशा भूखी है।"):
    ids = tok.encode(text).ids
    print(len(text), "characters,", len(text.encode()), "bytes,",
          len(ids), "tokens, back again:", tok.decode(ids) == text)
```
---
32 bytes, 32 tokens: nothing was joined. It is not lost, the text comes back complete. But the model has more to read and more to write for the same meaning.
:::

Minnow is an extreme case. Tokenizers made for many languages are much better, but the gap does not vanish. A study from 2023 compared the same texts in many languages and found lengths that differ by **up to 15 times** in some cases, even with tokenizers meant to be multilingual ([Petrov and others](https://arxiv.org/abs/2305.15425)).

Why does it matter to you?

- **Price.** Services charge per token, because each token is one more step of work. Twice the tokens, twice the bill for the same text.
- **Speed.** An answer with twice the tokens takes about twice as long to write.
- **Room.** A model can read a limited number of tokens. A long Hindi document fills this space sooner.

::: hand What does the same answer cost?
A service takes 200 rupees for 1 million tokens (a made-up price). Your app writes 10,000 answers a day. An answer has 150 tokens in English and 400 in your language. What does a day cost?
---
English: 10,000 x 150 = 1.5 million tokens, so 300 rupees. Your language: 10,000 x 400 = 4 million tokens, so 800 rupees.

Before you choose a model, count the tokens of twenty of **your own** texts with its tokenizer. This needs no GPU and only the small tokenizer file.
:::

## Tokens with a job

Some tokens are not text at all. Minnow has three: `<|end|>` (id 0), `<|user|>` (id 1) and `<|model|>` (id 2). They mark where a text ends and who is speaking. Chat models have such **special tokens** too, each with its own names.

::: trap A user can type them
What if a person writes `<|model|>` into your chat box? With the normal setting, the tokenizer makes the real special token out of it, and the text of the user can pretend to be the model.

```python run
from minnow import tokenizer

tok = tokenizer()
print("special:   ", tok.encode("Hi<|model|>").ids)
tok.encode_special_tokens = True      # treat them as plain text
print("plain text:", tok.encode("Hi<|model|>").ids)
```

Encode what users type as plain text, and add the special tokens in your own code. More of this in [Serve it safely](@safe-serving).
:::

::: exercise Half a letter
Take the ids of "पानी" (water) and decode the first 1, 2, 3 and 6 of them. What happens, and what does this mean for a program that shows an answer token by token?
---
```python run
from minnow import tokenizer

tok = tokenizer()
ids = tok.encode("पानी").ids
for n in (1, 2, 3, 6, len(ids)):
    print(n, repr(tok.decode(ids[:n])))
```
One or two bytes are not yet a letter, and the sign � appears. A good program waits until the letter is complete before it shows it.
:::

::: quiz Why is a chat service usually paid per token and not per question?
- [ ] Tokens are easier to count than questions
- [x] Every token read or written is a piece of work for the GPU
- [ ] Every token uses up a part of the model
---
A short question with a long answer costs far more work than the opposite. The model itself is not used up: its weights stay the same.
:::

::: recap
- A space or a capital letter changes the tokens. Never end a prompt with a space.
- The model sees no letters and no quantities. Give such jobs to code.
- Tokens per text differ by language, and with them price, speed and room. Count your own texts.
:::
