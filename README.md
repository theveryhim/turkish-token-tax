# The Turkish token tax

Send the same news sentence to GPT-4o in Turkish and in English, and the Turkish version costs about a third more.
Run it through the original English BERT tokenizer and it costs more than twice as much. Language models bill,
remember and generate in tokens, so a language that needs more tokens per idea pays more, fits less into the context
window and waits longer for every answer.

Turkish is a good test case. It is agglutinative: *evlerimizden* is *ev + ler + imiz + den*, "from our houses", one
word where English uses three. That raises the question this project set out to answer:

**Is the Turkish premium a property of the language, or of the tokenizer?**

I measured six tokenizers on 500 professionally translated Turkish-English sentence pairs from the WMT16 news test
set. The answer is the tokenizer, by a wide margin.

## What I found

| Tokenizer | Built for | Turkish tokens per English token | Turkish tokens / sentence | English tokens / sentence |
|---|---|---|---|---|
| `berturk` (`dbmdz/bert-base-turkish-cased`) | Turkish | **0.57** | 22.9 | 41.2 |
| `xlmr` (`xlm-roberta-base`) | 100 languages | **1.00** | 26.6 | 27.1 |
| `gpt4o` (`o200k_base`) | GPT-4o | **1.35** | 32.2 | 24.4 |
| `qwen` (`Qwen/Qwen2.5-7B`) | Qwen 2.5 | **1.52** | 37.0 | 25.0 |
| `gpt4` (`cl100k_base`) | GPT-4 | **1.79** | 43.2 | 24.7 |
| `bert` (`bert-base-cased`) | English | **2.19** | 55.3 | 25.6 |

![Parity and fertility by tokenizer](figures/parity_fertility.png)

**The same Turkish text costs anywhere from 23 to 55 tokens per sentence.** English barely moves: five of the six
tokenizers need 24.4 to 27.1 tokens for the English side. Nearly all of the variation in fairness comes from how a
tokenizer handles Turkish, and that depends on what its training corpus contained. The 95% bootstrap intervals are
narrow (about ±0.03) and do not overlap, so the ranking is not sampling noise.

**GPT-4o's tokenizer upgrade was a Turkish upgrade.** Going from `cl100k_base` to `o200k_base` doubled the vocabulary
and cut Turkish tokens by 26% while cutting English tokens by 1%. English was already well covered at 100K entries,
so the new entries went to other languages. You can see it in the pieces: GPT-4 spells *ağaç* "tree" as
`a|ğ|a|ç`, GPT-4o as `a|ğa|ç`, and GPT-4o keeps the possessive *-imiz* as one token where GPT-4 cuts it in two.

**A multilingual tokenizer can reach exact parity.** XLM-R, which is not Turkish-specific, lands at 1.00. So the
premium does not have to exist even in a model that serves 100 languages.

**A Turkish tokenizer overshoots.** BERTurk flips the premium: Turkish needs 43% fewer tokens than English, because
English text costs 41.2 tokens per sentence, 61% more than with English BERT. A tokenizer tuned for one language moves
the unfairness onto the others. The fair target is parity near 1.0.

**Efficiency and morphology are different things.** I expected the Turkish tokenizer to cut words at morpheme
boundaries. It has the *worst* boundary agreement of the six (F1 0.38), because it saves tokens by storing long
frequent chunks such as `evleri` "the houses" whole. XLM-R aligns best (F1 0.52, with 63% of its cuts landing
between morphemes).

| *evlerimizden* "from our houses" | Split |
|---|---|
| morphemes | `ev \| ler \| imiz \| den` |
| `gpt4o` | `ev \| ler \| imiz \| den` |
| `xlmr` | `ev \| lerimiz \| den` |
| `gpt4`, `qwen` | `ev \| ler \| im \| iz \| den` |
| `bert` | `e \| ##v \| ##ler \| ##im \| ##iz \| ##den` |
| `berturk` | `evleri \| ##mi \| ##z \| ##den` |

### What it means in money and memory

At GPT-4o's $2.50 per million input tokens, one million Turkish sentences cost **$80.43** against **$60.94** for the
same sentences in English, 32% more. A 128K context window holds **3,978** Turkish sentences against **5,251**
English ones, 24% fewer. The same surcharge applies to output tokens (usually the pricier ones), rate limits and
generation time. On the older GPT-4 tokenizer the Turkish surcharge was 75%, so a Turkish company's unit costs
depend on which tokenizer its provider happens to ship.

## How I measured it, and what nearly went wrong

**Counting tokens.** BERT-style tokenizers add `[CLS]` and `[SEP]` by default, so `"Hello world"` counts as 4
tokens. On short sentences those two extra tokens pull every ratio towards 1 and hide the gap, so special tokens are
excluded everywhere. For the tiktoken encodings I used `encode_ordinary`, because plain `encode` raises an error if
a sentence happens to contain a string like `<|endoftext|>`.

**Parity, not fertility.** Tokens per word looks like the natural measure, but it misleads across languages. The
Turkish side has 25% fewer words than the English side (7,399 against 9,833), so XLM-R needs more tokens per Turkish
word (1.80 against 1.38) and still reaches exact parity. The headline metric is therefore the per-pair ratio of
Turkish to English tokens, averaged over pairs, with the median and a bootstrap interval alongside it. Cost uses the
ratio of mean token counts instead, which is why GPT-4o shows 1.35 as parity and 1.32 as a cost ratio.

**A failure mode that didn't happen.** WordPiece maps a word containing an unseen character to a single `[UNK]`,
which would make English BERT look *cheaper* on Turkish than it really is. I tracked the unknown-token rate for this
reason. It was zero for every tokenizer: BERT's cased vocabulary contains all the Turkish letters.

**Scoring boundaries.** I hand-segmented 16 words into morphemes (the 10 probe words plus 6 of my own, 75 morphemes
in total) and compared each tokenizer's internal cut points with the morpheme boundaries. Offsets are counted in
bytes, so a byte-level tokenizer that splits a two-byte letter such as *ğ* can never get credit for that cut. Recall
rewards splitting a lot (English BERT cuts words into 9 pieces and recovers 69% of boundaries mostly by luck), so
precision is the better guide.

## Limits

- One domain (news) and 500 sentence pairs. The intervals are tight, but other genres may differ.
- Token counts measure cost and context use, not model quality. More tokens per word is linked to weaker downstream
  performance in other work, but I did not test any model here.
- The morpheme analysis is my own simplification of Turkish morphology, over 16 words. Treat the boundary scores as
  a ranking, and differences below about 0.1 in F1 as noise.
- Words in the segmentation study are tokenized without a leading space. Byte-level BPE tokenizers often split a
  word differently mid-sentence.
- Only input-token pricing at a single rate is modelled.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook tokenizer_tax.ipynb
```

The data and tokenizers download on first run (no login needed). Everything runs on a CPU in under a minute after
that. The notebook writes `results/*.csv` and `figures/parity_fertility.png`.

```
tokenizer_tax.ipynb   the full analysis
results/              metrics.csv, cost.csv, boundary.csv
figures/              parity_fertility.png
```

## Further reading

- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages*, NeurIPS 2023.
- Ahia et al., *Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models*, EMNLP 2023.
- Rust et al., *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models*, ACL 2021.
- Toraman et al., *Impact of Tokenization on Language Models: An Analysis for Turkish*, ACM TALLIP 2023.
