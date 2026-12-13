#!/usr/bin/env python3
"""
Stage 3: Corpus-driven phrase discovery.

Finds candidate expressions (1-3 grams) that are NOT already in the glossary and
ranks them by frequency, statistical association (PMI / NPMI / LLR), dispersion,
co-occurrence with known glossary entries, and contextual similarity to glossary
entries.

Only numpy is required. If `sentence-transformers` is installed, pass
`--embedder st` to use pretrained sentence embeddings for step 3.4; otherwise
context vectors are built from corpus-trained PPMI+SVD word vectors.

Inputs
  --corpus     one or more .txt files or directories (each line = one document
               unless --doc-per-file is set)
  --glossary   text file, one known expression per line (# comments allowed)
  --reference  optional general-language corpus for unigram keyness (LLR)

Outputs (in --out directory)
  candidates_all.csv    every candidate with all scores, flags and keep/drop reason
  candidates_ranked.csv kept candidates, ranked
  candidates_ranked.jsonl same, plus context examples and similarity evidence
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Text handling
# --------------------------------------------------------------------------- #

TOKEN_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Small built-in English stopword list; override with --stopwords.
DEFAULT_STOPWORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves
""".split()) | set("""
i'm i've i'd i'll you're you've you'd you'll he's she's it's we're we've we'd
we'll they're they've they'd they'll that's there's here's what's who's let's
isn't aren't wasn't weren't don't doesn't didn't can't couldn't won't wouldn't
shouldn't haven't hasn't hadn't im dont cant didnt doesnt isnt thats ive youre
also even still just really actually much many lot lots one two get got getting
make made go going goes went say said says think thought know knew want wanted
see seen look like well way thing things something anything everything nothing
someone anyone everyone people person time times year years day days back
yeah yes ok okay oh lol shit fuck fucking pretty sure maybe probably always
never ever already though although yet since us let us
""".split())


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def load_docs(paths: list[str], doc_per_file: bool) -> list[str]:
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(p.rglob("*.txt")) if p.is_dir() else [p])
    docs = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        if doc_per_file:
            docs.append(text)
        else:
            docs.extend(line for line in text.splitlines() if line.strip())
    return docs


def load_glossary(path: str) -> list[tuple[str, ...]]:
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            toks = tuple(tokenize(line))
            if toks:
                entries.append(toks)
    return sorted(set(entries))


class Corpus:
    """Sentences as token lists, with document ids."""

    def __init__(self, docs: list[str]):
        self.sents: list[list[str]] = []
        self.raw_sents: list[str] = []
        self.sent_doc: list[int] = []
        for d_id, doc in enumerate(docs):
            for s in SENT_RE.split(doc):
                toks = tokenize(s)
                if toks:
                    self.sents.append(toks)
                    self.raw_sents.append(s.strip())
                    self.sent_doc.append(d_id)
        self.n_docs = len(docs)
        self.n_tokens = sum(map(len, self.sents))


# --------------------------------------------------------------------------- #
# 3.1 N-gram extraction
# --------------------------------------------------------------------------- #

def extract_ngrams(corpus: Corpus, max_n: int = 3):
    """Counts, document sets and occurrence positions for 1..max_n grams.
    N-grams never cross sentence boundaries."""
    counts: Counter = Counter()
    docs: dict[tuple, set] = defaultdict(set)
    occ: dict[tuple, list] = defaultdict(list)  # (sent_idx, start)
    for s_idx, toks in enumerate(corpus.sents):
        d = corpus.sent_doc[s_idx]
        for n in range(1, max_n + 1):
            for i in range(len(toks) - n + 1):
                g = tuple(toks[i:i + n])
                counts[g] += 1
                docs[g].add(d)
                occ[g].append((s_idx, i))
    return counts, docs, occ


# --------------------------------------------------------------------------- #
# 3.2 Statistical association
# --------------------------------------------------------------------------- #

def _xlogx_ratio(k, e):
    return k * math.log(k / e) if k > 0 and e > 0 else 0.0


def llr_2x2(k11, k12, k21, k22) -> float:
    """Dunning's log-likelihood ratio (G²) for a 2x2 contingency table."""
    n = k11 + k12 + k21 + k22
    r1, r2 = k11 + k12, k21 + k22
    c1, c2 = k11 + k21, k12 + k22
    g2 = 0.0
    for k, r, c in ((k11, r1, c1), (k12, r1, c2), (k21, r2, c1), (k22, r2, c2)):
        g2 += _xlogx_ratio(k, r * c / n)
    return 2.0 * g2


def association(gram, counts, n_by_order) -> dict:
    """PMI / NPMI / LLR for a 2- or 3-gram. Trigrams are scored on both binary
    splits (w1 | w2 w3) and (w1 w2 | w3) and the *weaker* split is reported, so
    a trigram only scores high if it is cohesive as a whole."""
    n = len(gram)
    if n == 1:
        return {"pmi": None, "npmi": None, "llr": None}
    # One normaliser (token count) for joint and marginal probabilities keeps
    # NPMI within [-1, 1].
    N = n_by_order[1]
    c_xy = counts[gram]
    results = []
    for cut in range(1, n):
        left, right = gram[:cut], gram[cut:]
        # Marginals approximated by counts of the sub-grams in the corpus.
        c_x, c_y = counts[left], counts[right]
        p_xy, p_x, p_y = c_xy / N, c_x / N, c_y / N
        pmi = math.log2(p_xy / (p_x * p_y))
        npmi = max(-1.0, min(1.0, pmi / -math.log2(p_xy))) if p_xy < 1 else 1.0
        k11 = c_xy
        k12 = max(c_x - c_xy, 0)
        k21 = max(c_y - c_xy, 0)
        k22 = max(N - k11 - k12 - k21, 0)
        # Sign the LLR: negative when the words co-occur *less* than expected.
        sign = 1 if pmi >= 0 else -1
        results.append({"pmi": pmi, "npmi": npmi, "llr": sign * llr_2x2(k11, k12, k21, k22)})
    return min(results, key=lambda r: r["npmi"])


def unigram_keyness(counts, n1, ref_counts, ref_n) -> dict:
    """Signed LLR keyness of each unigram vs. a reference corpus."""
    out = {}
    for g, a in counts.items():
        if len(g) != 1:
            continue
        b = ref_counts.get(g, 0)
        k = llr_2x2(a, b, n1 - a, ref_n - b)
        over = (a / n1) > ((b + 0.5) / ref_n)
        out[g] = k if over else -k
    return out


# --------------------------------------------------------------------------- #
# 3.4 Contextual similarity (distributional vectors)
# --------------------------------------------------------------------------- #

def train_ppmi_svd(corpus: Corpus, window: int, dim: int, max_vocab: int):
    """Corpus-trained word vectors: PPMI co-occurrence matrix reduced by SVD."""
    freq = Counter(t for s in corpus.sents for t in s)
    vocab = [w for w, _ in freq.most_common(max_vocab)]
    idx = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    M = np.zeros((V, V), dtype=np.float64)
    for s in corpus.sents:
        ids = [idx.get(t, -1) for t in s]
        for i, wi in enumerate(ids):
            if wi < 0:
                continue
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i and ids[j] >= 0:
                    M[wi, ids[j]] += 1.0 / abs(i - j)
    total = M.sum()
    if total == 0:
        return idx, np.zeros((V, 1))
    row = M.sum(1, keepdims=True)
    col = M.sum(0, keepdims=True) ** 0.75  # context-distribution smoothing
    col = col / col.sum() * total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(M * total / (row @ col))
    ppmi = np.nan_to_num(np.maximum(pmi, 0), posinf=0.0, neginf=0.0)
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    k = min(dim, len(S))
    vecs = U[:, :k] * np.sqrt(S[:k])
    return idx, vecs


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class ContextEmbedder:
    """Represents an expression by the average embedding of the contexts it
    occurs in (the expression's own tokens are masked out so that similarity
    reflects *surroundings*, not surface overlap)."""

    def __init__(self, corpus: Corpus, mode: str, window: int, dim: int,
                 max_vocab: int, st_model: str):
        self.corpus, self.window, self.mode = corpus, window, mode
        self.center = None
        if mode == "st":
            from sentence_transformers import SentenceTransformer  # optional
            self.model = SentenceTransformer(st_model)
        else:
            self.idx, self.vecs = train_ppmi_svd(corpus, window, dim, max_vocab)

    def _context_text(self, s_idx, start, n):
        toks = self.corpus.sents[s_idx]
        left = toks[max(0, start - self.window):start]
        right = toks[start + n:start + n + self.window]
        return left, right

    def fit_center(self, n_samples=3000, seed=0):
        """Mean context vector of random corpus positions. Subtracting it
        removes the component every context shares (topic of the whole
        corpus), which otherwise pushes all similarities towards 1."""
        rng = np.random.default_rng(seed)
        pos = [(s, i) for s, toks in enumerate(self.corpus.sents) for i in range(len(toks))]
        pick = rng.choice(len(pos), size=min(n_samples, len(pos)), replace=False)
        self.center = self.embed([pos[k] for k in pick], 1, max_occ=n_samples, raw=True)

    def embed(self, occurrences, n, max_occ=200, raw=False) -> np.ndarray | None:
        occs = occurrences[:max_occ]
        if not occs:
            return None
        if self.mode == "st":
            texts = [" ".join(l + ["[MASK]"] + r) for l, r in
                     (self._context_text(s, i, n) for s, i in occs)]
            E = self.model.encode(texts, normalize_embeddings=True)
            m = E.mean(0)
            return m if raw else _unit(m - self.center if self.center is not None else m)
        acc = np.zeros(self.vecs.shape[1])
        used = 0
        for s, i in occs:
            l, r = self._context_text(s, i, n)
            for t in l + r:
                j = self.idx.get(t)
                if j is not None:
                    acc += self.vecs[j]
                    used += 1
        if not used:
            return None
        acc /= used
        if raw:
            return acc
        return _unit(acc - self.center if self.center is not None else acc)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def kwic(corpus: Corpus, s_idx, start, n, width=8) -> str:
    toks = corpus.sents[s_idx]
    l = " ".join(toks[max(0, start - width):start])
    m = " ".join(toks[start:start + n])
    r = " ".join(toks[start + n:start + n + width])
    return f"{l} [[{m}]] {r}".strip()


def glossary_cooccurrence(occ, glossary_sents: set[int], gram_occ) -> int:
    """Number of sentences in which the candidate co-occurs with any glossary
    entry (same sentence)."""
    return len({s for s, _ in gram_occ} & glossary_sents)


def contains_glossary(gram, glossary_set) -> bool:
    n = len(gram)
    for g in glossary_set:
        k = len(g)
        if k <= n and any(gram[i:i + k] == g for i in range(n - k + 1)):
            return True
    return False


def part_of_glossary(gram, glossary_set) -> bool:
    return any(contains_glossary(g, {gram}) for g in glossary_set if len(g) > len(gram))


def glossary_overlap_ratio(gram_occ, n, gloss_spans) -> float:
    """Share of the candidate's occurrences that overlap a glossary occurrence
    without being identical to it (e.g. 'rabbit near' vs. 'white rabbit')."""
    if not gram_occ:
        return 0.0
    hit = 0
    for s, i in gram_occ:
        for a, b in gloss_spans.get(s, ()):
            if i < b and a < i + n and (i, i + n) != (a, b):
                hit += 1
                break
    return hit / len(gram_occ)


def _singular(tok: str) -> str:
    for suf, rep_ in (("ies", "y"), ("es", ""), ("s", "")):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)] + rep_
    return tok


def inflection_key(gram) -> tuple:
    """Crude plural-insensitive key: 'single mothers' -> ('single', 'mother')."""
    return tuple(_singular(t) for t in gram)


def minmax(values):
    xs = [v for v in values if v is not None]
    if not xs:
        return lambda v: 0.0
    lo, hi = min(xs), max(xs)
    return lambda v: 0.0 if v is None or hi == lo else (v - lo) / (hi - lo)


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #

def run(args):
    docs = load_docs(args.corpus, args.doc_per_file)
    corpus = Corpus(docs)
    glossary = load_glossary(args.glossary)
    gset = set(glossary)
    # Ambiguous forms (ordinary words whose literal use dominates, e.g. "single",
    # "blue", "google") stay in the glossary, so they are never proposed as new,
    # but they are NOT used as anchors: their contexts would otherwise define
    # "glossary-like" for similarity, lift and the fragment/overlap filters.
    ambiguous = {g for g in glossary if all(t.isdigit() for t in g)}  # bare numbers
    if args.ambiguous:
        ambiguous |= set(load_glossary(args.ambiguous)) & gset
    anchors = [g for g in glossary if g not in ambiguous]
    gkeys = {inflection_key(g) for g in glossary}
    aset = set(anchors)
    stop = DEFAULT_STOPWORDS
    if args.stopwords:
        stop = {w.strip().lower() for w in Path(args.stopwords).read_text().splitlines() if w.strip()}
    print(f"[load] {corpus.n_docs} docs, {len(corpus.sents)} sentences, "
          f"{corpus.n_tokens} tokens, {len(glossary)} glossary entries")

    # 3.1 ----------------------------------------------------------------- #
    counts, gram_docs, occ = extract_ngrams(corpus, args.max_n)
    n_by_order = {n: sum(c for g, c in counts.items() if len(g) == n) or 1
                  for n in range(1, args.max_n + 1)}
    noise_floor = args.noise_floor
    pool = [g for g, c in counts.items() if c >= noise_floor]
    print(f"[3.1] {len(counts)} distinct n-grams, {len(pool)} above noise floor ({noise_floor})")

    # Sentences that contain a glossary entry, and glossary occurrences.
    gloss_occ = {g: occ.get(g, []) for g in glossary}
    gloss_sents = {s for g in anchors for s, _ in gloss_occ[g]}
    gloss_spans: dict[int, list] = defaultdict(list)
    for g in anchors:
        for s, i in gloss_occ[g]:
            gloss_spans[s].append((i, i + len(g)))
    found = [g for g in anchors if gloss_occ[g]]
    print(f"[gloss] {len(ambiguous)} forms marked ambiguous (excluded as anchors, still excluded as candidates)")
    print(f"[gloss] {len(found)}/{len(glossary)} glossary entries occur in corpus")

    # Optional reference corpus for unigram keyness.
    keyness = {}
    if args.reference:
        ref = Corpus(load_docs(args.reference, args.doc_per_file))
        ref_counts = Counter((t,) for s in ref.sents for t in s)
        keyness = unigram_keyness(counts, n_by_order[1], ref_counts, ref.n_tokens)

    # 3.4 embedder + glossary context vectors ---------------------------- #
    embedder = ContextEmbedder(corpus, args.embedder, args.window, args.dim,
                               args.max_vocab, args.st_model)
    embedder.fit_center()
    gloss_vecs = {}
    for g in found:
        v = embedder.embed(gloss_occ[g], len(g))
        if v is not None:
            gloss_vecs[g] = v
    G_keys = list(gloss_vecs)
    G = np.stack([gloss_vecs[g] for g in G_keys]) if G_keys else None

    # 3.2 + 3.3 ----------------------------------------------------------- #
    base_rate = len(gloss_sents) / max(len(corpus.sents), 1)
    print(f"[gloss] {base_rate:.0%} of sentences contain a glossary entry (co-occurrence baseline)")
    rows = []
    for g in pool:
        n = len(g)
        c = counts[g]
        a = association(g, counts, n_by_order)
        flags = []

        in_gloss = g in gset
        if in_gloss:
            flags.append("in_glossary")
        elif inflection_key(g) in gkeys:
            flags.append("variant_of_glossary_entry")
        if n > 1 and not in_gloss and contains_glossary(g, aset):
            flags.append("contains_glossary_entry")
        if part_of_glossary(g, aset):
            flags.append("part_of_glossary_entry")
        ovl = glossary_overlap_ratio(occ[g], n, gloss_spans)
        if ovl > 0 and "contains_glossary_entry" not in flags and "part_of_glossary_entry" not in flags:
            flags.append(f"overlaps_glossary={ovl:.2f}")
        # Phrase quality / linguistic plausibility heuristics.
        if g[0] in stop or g[-1] in stop:
            flags.append("stopword_edge")
        if all(t in stop for t in g):
            flags.append("all_stopwords")
        if any(t.isdigit() for t in g):
            flags.append("numeric")
        if any(len(t) < args.min_token_len for t in g if t not in stop):
            flags.append("short_token")
        if len(set(g)) < n:
            flags.append("repeated_token")

        disp = len(gram_docs[g])
        gco = glossary_cooccurrence(occ, gloss_sents, occ[g])
        n_sents = len({s for s, _ in occ[g]})
        # Shrink towards 1 with a prior worth `lift_prior` sentences, so a phrase
        # seen twice next to glossary terms does not get the maximum lift.
        a0 = args.lift_prior
        lift = ((gco + a0 * base_rate) / (n_sents + a0)) / base_rate if base_rate > 0 else None

        sim, nearest = None, None
        if G is not None:
            v = embedder.embed(occ[g], n)
            if v is not None:
                sims = G @ v
                j = int(np.argmax(sims))
                sim, nearest = float(sims[j]), " ".join(G_keys[j])

        # Decide keep/drop with an explicit reason (transparency, 3.3).
        reasons = []
        if in_gloss:
            reasons.append("already in glossary")
        elif "variant_of_glossary_entry" in flags:
            reasons.append("inflectional variant of a glossary entry")
        if "contains_glossary_entry" in flags or "part_of_glossary_entry" in flags:
            reasons.append("fragment/extension of a glossary entry")
        elif ovl >= args.max_glossary_overlap:
            reasons.append(f"mostly overlaps glossary occurrences ({ovl:.0%})")
        if "all_stopwords" in flags or "numeric" in flags:
            reasons.append("implausible phrase")
        if n > 1 and "stopword_edge" in flags and not args.keep_stopword_edges:
            reasons.append("starts/ends with stopword")
        if n == 1 and g[0] in stop:
            reasons.append("stopword")
        if n > 1 and a["npmi"] is not None and a["npmi"] < args.min_npmi:
            reasons.append(f"weak association (npmi<{args.min_npmi})")
        if n > 1 and a["llr"] is not None and a["llr"] < args.min_llr:
            reasons.append(f"not significant (llr<{args.min_llr})")
        if disp < args.min_docs:
            reasons.append(f"appears in <{args.min_docs} docs")

        below_freq = c < args.min_freq
        rescued = False
        if below_freq:
            # Rare-but-relevant rescue: keep infrequent candidates that sit in
            # glossary contexts or are contextually very close to an entry.
            if (gco >= 2 and lift is not None and lift >= args.rescue_lift) or \
                    (sim is not None and sim >= args.rescue_sim):
                rescued = True
                flags.append("rare_rescued")
            else:
                reasons.append(f"freq<{args.min_freq}")

        rows.append({
            "expression": " ".join(g), "n": n, "freq": c, "docs": disp,
            "pmi": a["pmi"], "npmi": a["npmi"], "llr": a["llr"],
            # Frequency-discounted NPMI used for ranking (PMI favours rare n-grams).
            "npmi_adj": a["npmi"] * c / (c + args.pmi_shrink) if a["npmi"] is not None else None,
            "keyness_llr": keyness.get(g) if n == 1 else None,
            "glossary_cooc_sents": gco, "glossary_lift": lift,
            "ctx_similarity": sim, "nearest_glossary": nearest,
            "flags": ";".join(flags),
            "kept": not reasons, "drop_reason": "; ".join(reasons),
            "_gram": g, "_rescued": rescued,
        })

    # Ranking: weighted sum of min-max-normalised evidence. Each component is
    # output separately so the ranking can be audited or re-weighted.
    kept = [r for r in rows if r["kept"]]
    nf = minmax([math.log1p(r["freq"]) for r in kept])
    na = minmax([r["npmi_adj"] if r["n"] > 1 else (r["keyness_llr"] and math.log1p(max(r["keyness_llr"], 0)))
                 for r in kept])
    nl = minmax([math.log1p(max(r["llr"], 0)) if r["llr"] is not None else None for r in kept])
    lg = lambda r: math.log(max(r["glossary_lift"] or 1e-9, 1.0))  # only lift > 1 counts
    ng = minmax([lg(r) for r in kept])
    ns = minmax([r["ctx_similarity"] for r in kept])
    w = dict(zip(["freq", "assoc", "llr", "gcooc", "sim"], args.weights))
    for r in rows:
        if not r["kept"]:
            r["score"] = None
            continue
        assoc_in = r["npmi_adj"] if r["n"] > 1 else (
            r["keyness_llr"] and math.log1p(max(r["keyness_llr"], 0)))
        r["score"] = (
            w["freq"] * nf(math.log1p(r["freq"]))
            + w["assoc"] * na(assoc_in)
            + w["llr"] * nl(math.log1p(max(r["llr"], 0)) if r["llr"] is not None else None)
            + w["gcooc"] * ng(lg(r))
            + w["sim"] * ns(r["ctx_similarity"])
        )
    kept.sort(key=lambda r: r["score"], reverse=True)
    print(f"[3.3] kept {len(kept)} / {len(rows)} candidates "
          f"({sum(r['_rescued'] for r in kept)} rare-but-relevant rescued)")

    # Output -------------------------------------------------------------- #
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["rank", "expression", "n", "score", "freq", "docs", "pmi", "npmi", "npmi_adj", "llr",
            "keyness_llr", "glossary_cooc_sents", "glossary_lift", "ctx_similarity", "nearest_glossary",
            "flags", "kept", "drop_reason"]

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)

    for r_i, r in enumerate(kept, 1):
        r["rank"] = r_i
    with open(out / "candidates_all.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, cols, extrasaction="ignore")
        wr.writeheader()
        for r in sorted(rows, key=lambda r: (not r["kept"], -(r["score"] or 0), -r["freq"])):
            wr.writerow({k: fmt(r.get(k)) for k in cols})
    with open(out / "candidates_ranked.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, cols[:-2], extrasaction="ignore")
        wr.writeheader()
        for r in kept[:args.top]:
            wr.writerow({k: fmt(r.get(k)) for k in cols[:-2]})
    with open(out / "candidates_ranked.jsonl", "w") as f:
        for r in kept[:args.top]:
            g = r["_gram"]
            examples = [kwic(corpus, s, i, len(g)) for s, i in occ[g][:args.examples]]
            gloss_examples = [kwic(corpus, s, i, len(g)) for s, i in occ[g]
                              if s in gloss_sents][:args.examples]
            rec = {k: r[k] for k in cols[:-2] if k in r}
            rec["contexts"] = examples
            rec["contexts_with_glossary_terms"] = gloss_examples
            rec["note"] = ("Contextual similarity is a lead for review, "
                           "not evidence of shared meaning.")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out / "anchors_excluded.txt").write_text(
        "\n".join(sorted(" ".join(g) for g in ambiguous)) + "\n")
    print(f"[out] wrote {out}/candidates_ranked.csv, candidates_ranked.jsonl, candidates_all.csv, anchors_excluded.txt")
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", nargs="+", required=True)
    p.add_argument("--glossary", required=True)
    p.add_argument("--reference", nargs="+", help="reference corpus for unigram keyness")
    p.add_argument("--out", default="stage3_out")
    p.add_argument("--doc-per-file", action="store_true", help="treat each file as one document")
    p.add_argument("--stopwords", help="file with one stopword per line")
    p.add_argument("--max-n", type=int, default=3)
    # 3.1 / 3.3 thresholds
    p.add_argument("--noise-floor", type=int, default=2, help="drop n-grams seen fewer times (3.1)")
    p.add_argument("--min-freq", type=int, default=5, help="normal minimum frequency (3.3)")
    p.add_argument("--min-docs", type=int, default=2, help="minimum number of documents")
    p.add_argument("--min-npmi", type=float, default=0.2)
    p.add_argument("--pmi-shrink", type=float, default=5,
                   help="ranking uses npmi * freq/(freq+k); larger k penalises rare n-grams more")
    p.add_argument("--lift-prior", type=float, default=10,
                   help="pseudo-sentences at baseline rate added to glossary lift")
    p.add_argument("--ambiguous", help="glossary forms not to use as anchors (one per line)")
    p.add_argument("--min-llr", type=float, default=3.84, help="3.84 ≈ p<0.05, 10.83 ≈ p<0.001")
    p.add_argument("--min-token-len", type=int, default=2)
    p.add_argument("--keep-stopword-edges", action="store_true")
    p.add_argument("--max-glossary-overlap", type=float, default=0.5,
                   help="drop candidates whose occurrences mostly straddle glossary entries")
    p.add_argument("--rescue-lift", type=float, default=2.0,
                   help="keep sub-min-freq candidates whose glossary lift is ≥ this")
    p.add_argument("--rescue-sim", type=float, default=0.5,
                   help="keep sub-min-freq candidates with ctx similarity ≥ this")
    # 3.4
    p.add_argument("--embedder", choices=["ppmi", "st"], default="ppmi")
    p.add_argument("--st-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--max-vocab", type=int, default=5000)
    # ranking / output
    p.add_argument("--weights", type=float, nargs=5, default=[1.0, 1.0, 0.5, 1.0, 1.5],
                   metavar=("FREQ", "ASSOC", "LLR", "GCOOC", "SIM"))
    p.add_argument("--top", type=int, default=200)
    p.add_argument("--examples", type=int, default=5)
    run(p.parse_args())


if __name__ == "__main__":
    main()
