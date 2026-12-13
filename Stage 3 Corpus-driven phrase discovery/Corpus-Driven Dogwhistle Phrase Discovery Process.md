# Corpus-Driven Dogwhistle Phrase Discovery: Process&#32;

## Method

The pipeline runs in five steps:

1. **N-gram extraction (3.1).** Count all unigrams, bigrams and trigrams within sentence boundaries. N-grams seen fewer than 2 times are discarded as noise: 287,357 distinct n-grams shrink to 41,234.
2. **Statistical association (3.2).** For bigrams and trigrams, compute PMI, normalised PMI (NPMI, range −1 to 1) and Dunning's log-likelihood ratio (LLR). A trigram is scored on its weaker split, so it only scores high if all three words belong together.
3. **Candidate filtering (3.3).** Drop a candidate when it is already in the glossary, a fragment or extension of a glossary entry, or a plural of one. Also drop candidates that start or end with a stopword, have NPMI below 0.2, LLR below 3.84 (p < 0.05), fewer than 5 occurrences, or appear in only 1 post. Rare candidates are rescued when they co-occur with glossary terms well above baseline or have very similar contexts.
4. **Contextual similarity (3.4).** Train word vectors on the corpus itself (PPMI co-occurrence matrix reduced by SVD, 100 dimensions). Represent each expression by the average vector of the words around it, with the expression masked. Compare it with every glossary entry by cosine similarity and record the nearest one.
5. **Ranking.** Measure how often a candidate shares a sentence with glossary terms, relative to the corpus baseline ("glossary lift"). The final score is a weighted sum of normalised frequency, association, LLR, lift and similarity.

## Results

The final run keeps 4,667 candidates. None of the expressions below is in the glossary file; each was checked against it. The table lists them in ranking order, skipping generic phrases.

| Expression | Occurrences | Glossary lift | Context similarity | Nearest glossary entry |
| --- | --- | --- | --- | --- |
| white knights | 20 | 2.96 | 0.935 | cucks |
| blue pill | 135 | 0.35 | 0.826 | young buck |
| blue pilled | 101 | 0.90 | 0.649 | cucks |
| alpha fucks | 8 | 2.89 | 0.855 | beta |
| bux | 30 | 4.19 | 0.954 | beta |
| red pill | 51 | 0.85 | 0.740 | young buck |
| simps | 78 | 2.50 | 0.936 | cucks |
| provider | 22 | 3.60 | 0.917 | beta |
| orbiter | 14 | 3.26 | 0.888 | beta |
| chad | 65 | 2.41 | 0.757 | beta |
| hit the wall | 10 | 2.07 | 0.567 | cleveland |
| pump and dump | 10 | 2.07 | 0.514 | coal burner |
| honk honk | 5 | 0.66 | 0.812 | clown world |

Lift is relative to the 19% of sentences that contain a glossary anchor; 1.0 means no more co-occurrence than chance.

### Notable finds

- **Manosphere vocabulary.** Most top candidates are MGTOW in-group terms (white knight, simp, orbiter, chad, alpha fucks / beta bux, hit the wall). They are coded or derogatory but missing from the glossary, which mostly covers the broader U.S. political context.
- **"honk honk".** It is used like "clown world" and appears as an in-group sign-off. The glossary lists the related form "Honkler", but not this one.
- **The pill family.** "red pill", "blue pill" and "blue pilled" occur in contexts similar to known dogwhistles but share a sentence with glossary terms less often than chance (lift 0.35 to 0.90). "blue pill" only became visible after "blue" stopped counting as an anchor.

### Remaining noise

- **Topic words.** "child support", "mothers" and "social media" reflect what the subreddits discuss, not necessarily a code.
- **Generic single words.** Ordinary words such as "lost", "rest", "action" and "bit" still rank high on context similarity.
- **Odd nearest matches.** Several candidates are closest to "young buck" or "cleveland", which look like artefacts of the small corpus rather than real semantic links.

## 
