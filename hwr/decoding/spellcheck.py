import re
from collections import Counter
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Set

WORD = re.compile(r"[A-Za-z]+")


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (ca != cb))
    return row[-1]


def deletions(word: str, max_deletes: int) -> Set[str]:
    out = {word}
    for k in range(1, min(max_deletes, len(word)) + 1):
        for positions in combinations(range(len(word)), k):
            out.add("".join(ch for i, ch in enumerate(word) if i not in positions))
    return out


def same_case_as(original: str, word: str) -> str:
    if len(original) > 1 and original.isupper():
        return word.upper()
    if original[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


class SpellChecker:
    def __init__(self, frequencies: Dict[str, int], dictionary: Optional[Iterable[str]] = None,
                 max_distance: int = 2, min_frequency: int = 2):
        self.frequencies = Counter({w.lower(): c for w, c in frequencies.items() if w.isalpha()})
        self.dictionary = {w.lower() for w in dictionary} if dictionary is not None else set(self.frequencies)
        self.dictionary |= set(self.frequencies)
        self.max_distance = max_distance
        self.index: Dict[str, List[str]] = {}
        for word, count in self.frequencies.items():
            if count < min_frequency:        # rare words are often typos themselves
                continue
            for key in deletions(word, max_distance):
                self.index.setdefault(key, []).append(word)

    @classmethod
    def from_words(cls, words: Iterable[str], **kwargs) -> "SpellChecker":
        return cls(Counter(w.lower() for w in words if w.isalpha()), **kwargs)

    @classmethod
    def from_nltk(cls, download: bool = True, **kwargs) -> "SpellChecker":
        import nltk

        for corpus in ("brown", "words"):
            try:
                nltk.data.find(f"corpora/{corpus}")
            except LookupError:
                if not download:
                    raise
                nltk.download(corpus, quiet=True)
        from nltk.corpus import brown, words

        return cls(Counter(w.lower() for w in brown.words() if w.isalpha()), words.words(), **kwargs)

    def suggestions(self, word: str) -> List[str]:
        word = word.lower()
        found = {candidate for key in deletions(word, self.max_distance) for candidate in self.index.get(key, ())}
        scored = [(levenshtein(word, c), -self.frequencies[c], c) for c in found]
        return [c for distance, _, c in sorted(scored) if distance <= self.max_distance]

    def correct_word(self, word: str) -> str:
        if not word.isalpha() or word.lower() in self.dictionary:
            return word
        options = self.suggestions(word)
        return same_case_as(word, options[0]) if options else word

    def correct(self, text: str) -> str:
        # only letter runs are touched; digits, punctuation and spaces stay as they are
        return WORD.sub(lambda match: self.correct_word(match.group(0)), text)
