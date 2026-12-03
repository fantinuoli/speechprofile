import math
import os

import pytest

from speechprofile import ReferenceCorpus, Speech, profile, read_conllu
from speechprofile.backends.annotator import agreement, annotate, build_prompt, cohen_kappa
from speechprofile.measures import detect_lists, syllables
from speechprofile.text import count_phrases, split_sentences, tokenize

FIX = os.path.join(os.path.dirname(__file__), "fixtures")

SPEECH_EN = ("Ladies and gentlemen, dear colleagues. Today I want to speak about three things: jobs, growth and security. "
             "First, jobs. In 2023, unemployment fell to 6.1 percent, but youth unemployment remains high. "
             "Why does this matter? Because our young people deserve better. Second, growth. "
             "However, growth alone is not enough. Finally, security, energy, food and digital resilience must go hand in hand.")


def approx(x, y, tol=1e-3):
    return abs(x - y) < tol


# ------------------------------------------------------------------ text layer
def test_sentence_splitter_handles_abbreviations():
    s = split_sentences("Mr. President, thank you. We agree. Do we?", "en")
    assert s == ["Mr. President, thank you.", "We agree.", "Do we?"]


def test_sentence_splitter_cjk():
    assert len(split_sentences("我们必须行动。这是关键！对吗？", "zh")) == 3


def test_count_phrases_prefers_longer_and_does_not_overlap():
    toks = tokenize("on the other hand, the other hand", "en")
    assert count_phrases(toks, ["on the other hand", "the other hand"], "en") == 2
    assert count_phrases(tokenize("ladies and gentlemen", "en"), ["ladies and gentlemen", "and"], "en") == 1


# ------------------------------------------------------------------ text-only measures
@pytest.fixture(scope="module")
def en_values():
    meta = {"requested_wpm": 120, "requested_words": 60, "glossary": ["youth unemployment", "carbon tax"]}
    return profile(Speech(SPEECH_EN, "en", id="s1", meta=meta))


def test_lengths_and_adherence(en_values):
    n = len(tokenize(SPEECH_EN, "en"))
    assert en_values["ADH.WORDS"] == n
    assert approx(en_values["ADH.LENGTH_DEV"], (n - 60) / 60)
    assert en_values["ADH.GLOSSARY"] == 0.5
    assert approx(en_values["DEL.DURATION"], n / 120)


def test_rhetorical_and_orality_counts(en_values):
    sents = split_sentences(SPEECH_EN, "en")
    assert len(sents) == 9
    assert approx(en_values["RHE.ORDINAL_OPENERS"], 100 * 3 / 9)   # First, Second, Finally
    assert approx(en_values["RHE.QUESTIONS"], 100 * 1 / 9)
    assert approx(en_values["RHE.TRIADS"], 100 * 1 / 9)           # jobs, growth and security
    assert en_values["RHE.LONG_LISTS"] > 0                          # security, energy, food and ...
    assert approx(en_values["ORA.DIRECT_ADDRESS"], 1000 * 2 / en_values["ADH.WORDS"])
    assert en_values["INF.NUMBERS"] > 0


def test_requirements_yield_nan_not_errors(en_values):
    for mid in ("SYN.MDD", "INF.SURPRISAL", "ORA.FORMULAICITY", "AUD.WPM", "RHE.LLM_IRONY"):
        assert math.isnan(en_values[mid])


def test_mattr_window_and_ttr_fallback():
    v = profile(Speech("a b a b", "en"), select=["LEX.MATTR"])
    assert v["LEX.MATTR"] == 0.5
    words = " ".join(["alpha", "beta", "gamma", "delta"] * 30)
    v = profile(Speech(words, "en"), select=["LEX.MATTR"], config={"mattr_window": 4})
    assert v["LEX.MATTR"] == 1.0


def test_word_frequency_orders_vocabulary():
    common = profile(Speech("We need more jobs and better schools for our children.", "en"))
    rare = profile(Speech("Photovoltaic interconnectors necessitate transboundary harmonisation.", "en"))
    assert rare["LEX.ZIPF_MEAN"] < common["LEX.ZIPF_MEAN"]
    assert rare["LEX.RARE_SHARE"] > common["LEX.RARE_SHARE"]


def test_syllables():
    assert syllables("parliament", "en", "en_GB") >= 3
    assert syllables("我们", "zh") == 2


def test_list_detection():
    co = ["and", "or"]
    assert detect_lists("We want jobs, growth and security.", "en", co) == [3]
    assert detect_lists("Bread, milk, eggs, cheese and butter are expensive.", "en", co) == [5]
    assert detect_lists("Prices rose and fell.", "en", co) == []


def test_other_languages_have_lexica():
    for lang, text in {"de": "Meine Damen und Herren, erstens wir müssen handeln.",
                       "fr": "Mesdames et messieurs, premièrement nous devons agir.",
                       "es": "Señoras y señores, en primer lugar nosotros debemos actuar.",
                       "it": "Signore e signori, in primo luogo noi dobbiamo agire."}.items():
        v = profile(Speech(text, lang))
        assert v["ORA.DIRECT_ADDRESS"] > 0, lang
        assert v["ORA.PRON_1P"] > 0, lang
        assert v["RHE.ORDINAL_OPENERS"] > 0, lang


def test_first_person_verbs_for_pro_drop_languages():
    from speechprofile.backends.ud import UDDocument, UDSentence, UDToken
    ud = UDDocument([UDSentence([
        UDToken(1, "Debemos", "deber", "AUX", 2, "aux", "Mood=Ind|Number=Plur|Person=1|Tense=Pres|VerbForm=Fin"),
        UDToken(2, "actuar", "actuar", "VERB", 0, "root", "VerbForm=Inf"),
        UDToken(3, "y", "y", "CCONJ", 4, "cc"),
        UDToken(4, "es", "ser", "AUX", 2, "conj", "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin")])])
    v = profile(Speech("Debemos actuar y es urgente.", "es"), ud=ud)
    assert v["ORA.FIRST_PERSON_VERBS"] == 0.5


# ------------------------------------------------------------------ UD-based measures
def test_ud_measures_match_hand_computation():
    ud = read_conllu(os.path.join(FIX, "en_sample.conllu"))
    v = profile(Speech("The committee that we created adopted the report. Angela Merkel visited Paris.", "en"), ud=ud)
    assert approx(v["SYN.MDD"], 18 / 10)
    assert approx(v["LEX.DENSITY"], 8 / 12)
    assert approx(v["INF.NAMES"], 100 * 2 / 12)
    assert approx(v["INF.IDEA_DENSITY"], 3 / 12)
    assert approx(v["SYN.TREE_DEPTH"], 3.5)
    assert approx(v["SYN.CLAUSES"], 1.5)
    assert approx(v["SYN.SUBORDINATION"], 1 / 3)
    assert approx(v["SYN.VERB_FINAL"], 1.0)
    assert approx(v["LEX.NOUN_VERB"], 5 / 3)
    ndd1 = abs(math.log(2 / math.sqrt(6 * 8)))
    ndd2 = abs(math.log((4 / 3) / math.sqrt(3 * 4)))
    assert approx(v["SYN.NDD"], (ndd1 + ndd2) / 2)


def test_german_verb_final_subordinate_clause():
    ud = read_conllu(os.path.join(FIX, "de_sample.conllu"))
    v = profile(Speech("Ich glaube, dass die Kommission handeln muss.", "de"), ud=ud)
    assert v["SYN.VERB_FINAL"] == 1.0
    assert approx(v["SYN.SUBORDINATION"], 0.5)


# ------------------------------------------------------------------ LM, reference, audio, LLM
def test_surprisal_and_information_rate():
    sp = Speech("one two three four", "en", meta={"requested_wpm": 120})
    v = profile(sp, surprisal=[8.0, 10.0, 12.0, 10.0])
    assert v["INF.SURPRISAL"] == 10.0
    assert v["DEL.INFO_RATE"] == 10.0 * 2.0          # 10 bits/word x 2 words/s


def test_formulaicity_leave_one_out():
    ref = ReferenceCorpus.from_records([
        {"id": "a", "lang": "en", "text": "I would like to thank the rapporteur. I would like to thank you."},
        {"id": "b", "lang": "en", "text": "I would like to thank the presidency."},
    ])
    v = profile(Speech("I would like to thank everyone.", "en", id="new"), reference=ref)
    assert v["ORA.FORMULAICITY"] == 0.75   # 3 of 4 trigrams recur >= 2 times
    v_self = profile(Speech("I would like to thank the presidency.", "en", id="b"), reference=ref)
    assert v_self["ORA.FORMULAICITY"] < 1.0  # own n-grams are excluded


def test_audio_measures():
    words, t = [], 0.0
    for i in range(10):
        words.append({"word": f"w{i}", "start": t, "end": t + 0.3})
        t += 0.3 + (1.0 if i == 4 else 0.1)
    sp = Speech(" ".join(w["word"] for w in words), "en", meta={"requested_wpm": 120})
    v = profile(sp, audio_words=words, pitch_hz=[100, 200, 100, 200])
    total = words[-1]["end"]
    assert approx(v["AUD.WPM"], 60 * 10 / total)
    assert approx(v["AUD.PAUSE_RATE"], 60 * 1 / total)
    assert approx(v["AUD.PAUSE_MEAN"], 1.0)
    assert approx(v["AUD.ARTIC_RATE"], 60 * 10 / (total - 1.0))
    assert approx(v["AUD.F0_SD"], 6.0)                  # +/- 6 semitones around the median
    assert approx(v["AUD.RATE_DEV"], (v["AUD.WPM"] - 120) / 120)


def test_llm_annotator_roundtrip_and_agreement():
    def fake_llm(prompt):
        assert "three_part_lists" in prompt
        return 'Here you go: {"enumerations": 2, "three_part_lists": 1, "contrastive_pairs": 0, ' \
               '"rhetorical_questions": 1, "irony": 0, "quotations": 0}'
    ann = annotate("text", "en", fake_llm)
    assert ann["enumerations"] == 2
    v = profile(Speech(" ".join(["word"] * 500), "en"), annotations=ann)
    assert v["RHE.LLM_ENUMERATIONS"] == 4.0             # per 1000 words
    assert "Speech (language: en)" in build_prompt("x", "en")
    a = [{"irony": 0}, {"irony": 1}, {"irony": 2}, {"irony": 0}]
    b = [{"irony": 0}, {"irony": 1}, {"irony": 1}, {"irony": 1}]
    res = agreement(a, b, ["irony"])
    assert approx(res["irony"]["kappa_presence"], cohen_kappa([0, 1, 1, 0], [0, 1, 1, 1]))
    assert approx(cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
