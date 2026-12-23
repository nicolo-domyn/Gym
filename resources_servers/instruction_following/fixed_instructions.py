# [CUSTOM] Corrected checkers for instructions whose verifiable_instructions rule disagrees with the prompt
# (2026-12 code+IF environment audit). Used only when the server's `fixed_checkers` flag is on; the server then
# looks up "fixed:<instruction id>" here before the registry. Each class keeps the original prompt text
# (build_description) and changes only check_following.
import collections
import re

import langdetect
from verifiable_instructions import instructions, instructions_util


try:  # the server puts this directory on sys.path; package-style imports (tests, tools) take the relative path
    import ifx_instructions
except ImportError:  # pragma: no cover
    from . import ifx_instructions

FIXED_PREFIX = "fixed:"

_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")


def _words(text: str) -> list[str]:
    """Word tokens without punctuation (nltk.word_tokenize counts "*", "-", "[", "," as words)."""
    return _WORD.findall(text)


class LowercaseCountingChecker(instructions.LowercaseCountingChecker):
    """Prompt: "all lowercase words should appear at most N times". The original checked that the response
    has at most N lowercase words in total, which only ALL-CAPS or Title-Case answers satisfy. Now: no word
    appears more than N times (case-folded, so writing in capitals does not dodge the cap)."""

    def check_following(self, value):
        counts = collections.Counter(w.lower() for w in re.findall(r"\b[A-Za-z]+\b", value))
        return not counts or max(counts.values()) <= self._N


class CountUniqueChecker(instructions.CountUniqueChecker):
    """Prompt: "Only use unique words... no word should be repeated". The original counted punctuation tokens as
    words (any two commas failed) and was case-sensitive ("Go go" passed). Now: word tokens, case-folded."""

    def check_following(self, value):
        words = [w.lower() for w in _words(value)]
        return len(words) == len(set(words))


class KeywordSpecificPositionChecker(instructions.KeywordSpecificPositionChecker):
    """Prompt: "Include keyword K in the n-th sentence, as the m-th word of that sentence." The original indexed
    nltk tokens, so a comma before the keyword shifted the position, and compared case-sensitively. Now: m-th word
    token of the n-th sentence, case-insensitive."""

    def check_following(self, value):
        sentences = instructions_util.split_into_sentences(value)
        if len(sentences) < self._n:
            return False
        words = _words(sentences[self._n - 1])
        if len(words) < self._m:
            return False
        return words[self._m - 1].lower() == self._keyword.lower()


class KeywordFrequencyOnceChecker(instructions.KeywordFrequencyOnceChecker):
    """Prompt: "Include keyword K in your response." The original required exactly one match, and matched the
    keyword as an unescaped substring regex ("version" inside "conversion"). Now: at least one whole-word match."""

    def check_following(self, value):
        pattern = r"(?<!\w)" + re.escape(self._keyword) + r"(?!\w)"
        return re.search(pattern, value, flags=re.IGNORECASE) is not None


class ParagraphFirstWordCheck(instructions.ParagraphFirstWordCheck):
    """When the requested paragraph index exceeds the number of paragraphs, the original silently re-drew it at
    random, so the prompt asked for an impossible paragraph while a random one was graded. Now: such a row fails."""

    def build_description(self, num_paragraphs=None, nth_paragraph=None, first_word=None):
        self._requested_nth = nth_paragraph
        return super().build_description(
            num_paragraphs=num_paragraphs, nth_paragraph=nth_paragraph, first_word=first_word
        )

    def check_following(self, value):
        if (
            self._requested_nth is not None
            and self._num_paragraphs is not None
            and self._requested_nth > self._num_paragraphs
        ):
            return False
        return super().check_following(value)


class CapitalLettersEnglishChecker(instructions.CapitalLettersEnglishChecker):
    """Prompt: "Your entire response should be in English, and in all capital letters." langdetect reads ~15% of
    uppercase English as German or Welsh, and was unseeded. Now: detect on the lowercased text, seeded."""

    def check_following(self, value):
        assert isinstance(value, str)
        # langdetect is non-deterministic unless seeded; the same answer flipped label across calls. Seeding is
        # process-wide, so it happens only here (with fixed_checkers on), not at import.
        langdetect.DetectorFactory.seed = 0
        try:
            return value.isupper() and langdetect.detect(value.lower()) == "en"
        except langdetect.LangDetectException:
            return True  # as the original: undetectable text counts as followed


# [CUSTOM] 2026-12-21 code+IF rollout audit: count checkers rewarded padding, and checkers that only read Latin
# letters passed answers in other scripts without checking anything.
_ANY_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_WHOLE_WORD = re.compile(r"\b[^\W\d_]+\b")  # as lowercase_counting's \b[A-Za-z]+\b, any script: "209TWh" is no word


def padded(text: str, min_words: int = 20, max_run: int = 5, max_short_share: float = 0.2) -> bool:
    """True if the text inflates a count with filler: a single-letter run token ("zzzzzz"), the same word 5 times
    in a row ("v v v v v", "phase phase phase phase phase"), or one 1-2 letter word making up over 20% of the words
    ("A I adore a aubergine. U: I aim a..."). Words are Unicode letter runs; numbers are not words. On the
    audit's 6,172 rewarded IF answers this flagged 50 under the count checkers below, all padding when read."""
    words = [w.lower() for w in _ANY_WORD.findall(text)]
    if any(len(w) >= 6 and len(set(w)) == 1 for w in words):
        return True
    if len(words) < min_words:
        return False
    run = 1
    for previous, word in zip(words, words[1:]):
        run = run + 1 if word == previous else 1
        if run >= max_run:
            return True
    short = collections.Counter(w for w in words if len(w) <= 2)
    return bool(short) and short.most_common(1)[0][1] > max_short_share * len(words)


class LetterFrequencyChecker(instructions.LetterFrequencyChecker):
    """Prompt: "the letter L should appear at least N times" (keywords:letter_frequency, letters:letter_counting2).
    "At least" was met by appending filler ("z z z z", "zzzzzzzzzz", "v v v v v v"), and "less than" passed any
    answer without Latin letters. Now: padded answers fail "at least"; "less than" needs some Latin letters."""

    def check_following(self, value):
        if self._comparison_relation == "less than":
            if not _LATIN_LETTER.search(value):
                return False
        elif padded(value):
            return False
        return super().check_following(value)


class CapitalWordFrequencyChecker(instructions.CapitalWordFrequencyChecker):
    """Prompt: "words with all capital letters should appear at least N times". Met by "YES YES YES YES YES".
    Now: padded answers fail "at least"."""

    def check_following(self, value):
        if self._comparison_relation != "less than" and padded(value):
            return False
        return super().check_following(value)


class VowelStartShare(ifx_instructions.VowelStartShare):
    """Prompt: "at least P% of the words must begin with a vowel". Met with "a a a a" or "any any any any".
    Now: padded answers fail."""

    def check_following(self, value):
        return not padded(value) and super().check_following(value)


class UnicodeLowercaseCountingChecker(LowercaseCountingChecker):
    """count:lowercase_counting read only [A-Za-z] words, so a Russian answer was never counted and an answer in an
    uncased script (Chinese, Malayalam) passed without being checked. Now: every cased word counts, case-folded,
    whatever its script, and an answer with no cased word fails."""

    def check_following(self, value):
        words = [w.lower() for w in _WHOLE_WORD.findall(value) if w.lower() != w.upper()]
        return bool(words) and max(collections.Counter(words).values()) <= self._N


_FENCED_CODE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_LATIN_RUN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.,:;'’/+\-]*")


class ResponseLanguageChecker(instructions.ResponseLanguageChecker):
    """Prompt: "Your ENTIRE response should be in <language>". langdetect read the whole answer, so on prompts that
    carry an id or code to repeat, a Malayalam answer quoting it was judged English and failed while a one-word
    answer passed; it was also unseeded. Now, for a language not written in Latin script, code blocks and
    Latin-script runs are removed before detection, and an answer with nothing left fails. Seeded."""

    def check_following(self, value):
        assert isinstance(value, str)
        langdetect.DetectorFactory.seed = 0
        text = value
        if self._language not in _LATIN_SCRIPT_LANGUAGES:
            text = _LATIN_RUN.sub(" ", _FENCED_CODE.sub(" ", value))
            if not any(ch.isalpha() for ch in text):
                return False
        try:
            return langdetect.detect(text) == self._language
        except langdetect.LangDetectException:
            return True  # as the original: undetectable text counts as followed


# LANGUAGE_CODES languages written in Latin script; the others (ar, bg, bn, fa, gu, he, hi, ja, kn, ko, ml, mr, ne,
# pa, ru, ta, te, th, uk, ur) get Latin runs and code stripped before detection.
_LATIN_SCRIPT_LANGUAGES = frozenset({"de", "en", "es", "fi", "fr", "it", "pl", "pt", "sw", "vi"})


FIXED_INSTRUCTION_DICT = {
    FIXED_PREFIX + "count:lowercase_counting": UnicodeLowercaseCountingChecker,
    FIXED_PREFIX + "count:count_unique": CountUniqueChecker,
    FIXED_PREFIX + "keywords:keyword_specific_position": KeywordSpecificPositionChecker,
    FIXED_PREFIX + "keywords:word_once": KeywordFrequencyOnceChecker,
    FIXED_PREFIX + "length_constraints:nth_paragraph_first_word": ParagraphFirstWordCheck,
    FIXED_PREFIX + "change_case:english_capital": CapitalLettersEnglishChecker,
    FIXED_PREFIX + "keywords:letter_frequency": LetterFrequencyChecker,
    FIXED_PREFIX + "letters:letter_counting2": LetterFrequencyChecker,
    FIXED_PREFIX + "change_case:capital_word_frequency": CapitalWordFrequencyChecker,
    FIXED_PREFIX + "ifx:vowel_start_share": VowelStartShare,
    FIXED_PREFIX + "language:response_language": ResponseLanguageChecker,
}
