# speechprofile

**Mechanical, theory-linked evaluation of practice speeches for interpreter training.**

Repository: https://github.com/fantinuoli/speechprofile

`speechprofile` computes 49 transparent indicators for speeches (generated or authentic) and runs the analyses needed to check whether AI-generated practice speeches are *controllable*, *genre-authentic* and *deliverable*: the three properties of the pedagogically suitable practice speech defined in the accompanying paper. No model is trained. Every indicator is a counting rule, a lookup in a frequency list, a computation on a Universal Dependencies parse, a score from an existing language model, or a validated LLM annotation, and every indicator is linked to the literature that motivates it.

> Status: research software, v0.1. Lexical resources are provided for EN, DE, FR, ES and IT. Other languages work for all measures except the lexicon-based ones, and can be added with a JSON file (see *Adding a language*).

## Install

```bash
pip install -e .                 # core: numpy, scipy, pandas, wordfreq, pyphen
pip install -e ".[parse]"        # + Stanza (syntactic and POS measures)
pip install -e ".[lm]"           # + transformers/torch (surprisal, information rate)
pip install -e ".[audio]"        # + parselmouth (pitch from WAV files)
pip install -e ".[test]" && pytest
```

## Quick start

```python
from speechprofile import Speech, profile
values = profile(Speech(text, lang="en", meta={"requested_wpm": 120, "requested_words": 700}))
values["LEX.RARE_SHARE"], values["SYN.SENT_LEN"], values["RHE.TRIADS"]
```

Command line:

```bash
speechprofile measures                                   # print the catalogue
speechprofile profile corpus.jsonl -o features.csv [--stanza] [--surprisal-model NAME] [--conllu-dir DIR]
speechprofile analyse features.csv -o report.md --corpus corpus.jsonl
```

`examples/toy_corpus.jsonl` is a six-speech toy corpus written for illustration only. It shows the workflow and the report format; its numbers mean nothing. `examples/full_pipeline.py` shows the optional back-ends.

## Corpus format (JSON Lines)

| key | required | meaning |
|---|---|---|
| `id`, `text`, `lang` | yes | identifier, transcript or generated text, ISO 639-1 code |
| `source` | for analyses | `generated` or `authentic` |
| `level` | authentic | expert-assigned level (e.g. Speech Repository level as an ordinal 1-5) |
| `requested_level` | generated | level requested at generation time |
| `condition`, `model`, `topic` | optional | experimental factors used for grouping |
| `requested_words`, `requested_wpm`, `glossary` | optional | request parameters (adherence and delivery measures) |
| `conllu` | optional | path to a pre-computed parse (any UD parser) |
| `audio_words` | optional | path to a JSON list of `{word, start, end}` timestamps (e.g. from forced alignment or Whisper) |
| `pitch_hz` | optional | list of voiced F0 samples (or use `measures.pitch_from_wav`) |

## Requirement tiers

Measures declare what they need. If a requirement is missing, the measure returns `NaN` rather than failing, so feature tables always have the same columns.

| tier | what it needs | example measures |
|---|---|---|
| text only | nothing beyond the text | length, sentence length, MATTR, Zipf frequency, numbers, questions, lists, discourse markers, pronouns |
| `ud` | a Universal Dependencies parse (Stanza, spaCy, UDPipe, or CoNLL-U files) | lexical density, nominalisation, dependency distance, clauses, subordination, verb-final clauses, names, idea density |
| `lm` | per-word surprisal from an existing causal LM | mean surprisal, information rate (bits/s) |
| `llm` | counts from an LLM annotator, **validated against human annotation** | enumerations, three-part lists, contrastive pairs, rhetorical questions, irony, quotations |
| `ref` | a reference corpus of authentic speeches | formulaicity |
| `meta` | request parameters | length deviation, glossary coverage, duration, syllable rate |
| `audio` | word timestamps of the voiced speech | realised rate, articulation rate, pauses, pitch variability |

## Analyses (validation layers 1-3)

| function | layer | question | statistics |
|---|---|---|---|
| `controllability(gen)` | 1 Specification | Do indicators move monotonically with the requested level? | Spearman rho, Jonckheere-Terpstra trend test (Holm-adjusted), epsilon-squared, monotonic medians |
| `calibration(gen, ref)` | 2 Calibration | Is a generated level-k speech like authentic level-k speeches? | share inside the authentic q10-q90 range per feature; nearest authentic level centroid (Mahalanobis, shrinkage); quadratic weighted kappa; mean level gap |
| `fidelity(gen, ref)` | 3 Genre fidelity | Where do generated and authentic speeches differ? | Cliff's delta per feature (level-matched), Mann-Whitney with Fisher combination, Holm |
| `diversity(records)` | 3 | Are generated speeches varied or template-like? | distinct-n, mean pairwise n-gram Jaccard |

Layers 4 to 6 (deliverability, processing equivalence, learning) need listeners or interpreters. The `AUD.*` measures support layer 4.

## Measure catalogue

| ID | Measure | Construct / dimension | Layer | Requires | Theory |
|---|---|---|---|---|---|
| `ADH.WORDS` | Length (words) | controllability / delivery | 1 | text only | Speech length as level descriptor (EC DG SCIC, n.d.) |
| `ADH.LENGTH_DEV` | Length deviation (proportion) | controllability / delivery | 1 | meta | Specification fidelity (Section 7) |
| `ADH.GLOSSARY` | Glossary coverage (proportion) | controllability / content | 1 | meta | Preparation-based practice (Setton & Dawrant 2016) |
| `DEL.DURATION` | Duration at requested rate (minutes) | controllability / delivery | 1 | meta | Length and rate descriptors (EC DG SCIC, n.d.) |
| `DEL.SYLL_PER_WORD` | Syllables per word (syllables/word) | controllability / delivery | 1 | text only | Delivery rate (Gerver 1969; Pio 2003) |
| `DEL.SYLL_RATE` | Syllable rate at requested speed (syllables/s) | controllability / delivery | 1 | meta | Delivery rate (Gerver 1969; Pio 2003; Seeber 2017) |
| `DEL.INFO_RATE` | Information rate (bits/s) | controllability / informational | 1 | lm, meta | Input load as information per unit time (Gile 2009; Plevoets & Defrancq 2016) |
| `LEX.MATTR` | Lexical diversity (MATTR) (ratio) | controllability / lexical | 1 | text only | Covington & McFall 2010 |
| `LEX.ZIPF_MEAN` | Mean word frequency (Zipf) | controllability / lexical | 1 | text only | Lexical load (Plevoets & Defrancq 2016, 2018) |
| `LEX.RARE_SHARE` | Rare-word share (proportion) | controllability / lexical | 1 | text only | Lexical load; vocabulary difficulty descriptor (EC DG SCIC, n.d.) |
| `LEX.VERY_RARE_SHARE` | Very-rare-word share (proportion) | controllability / lexical | 1 | text only | Specialisation descriptor (EC DG SCIC, n.d.) |
| `LEX.DENSITY` | Lexical density (proportion) | controllability / lexical | 1 | ud | Plevoets & Defrancq 2016, 2018 |
| `LEX.NOMINALISATION` | Nominalisation rate (per 100 words) | genre authenticity / lexical | 3 | ud | LLM nominal style (Reinhart et al. 2025); informational density |
| `LEX.NOUN_VERB` | Noun/verb ratio (ratio) | genre authenticity / lexical | 3 | ud | Nominal vs verbal style; orality (Déjean Le Féal 1982; Reinhart et al. 2025) |
| `SYN.SENT_LEN` | Mean sentence length (words) | controllability / syntactic | 1 | text only | Liu & Chiu 2009 |
| `SYN.MDD` | Mean dependency distance (words) | controllability / syntactic | 1 | ud | Gibson 1998; Liu 2008; Liang et al. 2017 |
| `SYN.NDD` | Normalised dependency distance (index) | controllability / syntactic | 1 | ud | Lei & Jockers 2020 |
| `SYN.TREE_DEPTH` | Mean maximal tree depth (levels) | controllability / syntactic | 1 | ud | Embedding depth and syntactic load (Seeber 2011) |
| `SYN.CLAUSES` | Clauses per sentence (clauses) | controllability / syntactic | 1 | ud | Syntactic complexity (Liu, Cheung & Liu 2023) |
| `SYN.SUBORDINATION` | Subordination ratio (proportion) | controllability / syntactic | 1 | ud | Syntactic complexity; structure descriptor (EC DG SCIC, n.d.) |
| `SYN.VERB_FINAL` | Verb-final subordinate clauses (proportion) | controllability / syntactic | 1 | ud | Structural asymmetry and load peaks (Seeber 2011; Seeber & Kerzel 2012) |
| `INF.NUMBERS` | Numbers (per 100 words) | controllability / informational | 1 | text only | Problem triggers (Gile 2009); factual density descriptor (EC DG SCIC, n.d.) |
| `INF.NAMES` | Proper names (per 100 words) | controllability / informational | 1 | ud | Problem triggers (Gile 2009) |
| `INF.IDEA_DENSITY` | Idea density (propositions/word) | controllability / informational | 1 | ud | Brown et al. 2008; information density (Liu & Chiu 2009) |
| `INF.SURPRISAL` | Mean surprisal (bits/word) | controllability / informational | 1 | lm | Anticipation (Chernov 2004); information density |
| `RHE.QUESTIONS` | Questions (per 100 sentences) | genre authenticity / rhetorical | 3 | text only | Rhetorical questions as structural signals (Section 3.3) |
| `RHE.DISCOURSE_MARKERS` | Discourse markers (per 100 words) | genre authenticity / rhetorical | 3 | text only | Signposting supports segmentation and anticipation (Chernov 2004) |
| `RHE.CONTRAST` | Contrast markers (per 100 words) | controllability / rhetorical | 1 | text only | Contrastive pairs (Atkinson 1984); changes of direction descriptor (EC DG SCIC, n.d.) |
| `RHE.ORDINAL_OPENERS` | Ordinal openers (per 100 sentences) | controllability / rhetorical | 1 | text only | Enumeration as problem trigger and structure signal (Gile 2009; Chernov 2004) |
| `RHE.TRIADS` | Three-part lists (heuristic) (per 100 sentences) | genre authenticity / rhetorical | 3 | text only | Atkinson 1984; redundancy and anticipation (Chernov 2004) |
| `RHE.LONG_LISTS` | Enumerations of 4+ items (heuristic) (per 100 sentences) | controllability / rhetorical | 1 | text only | Enumerations as problem triggers (Gile 2009); descriptor (EC DG SCIC, n.d.) |
| `RHE.LLM_ENUMERATIONS` | Enumerations (LLM) (per 1000 words) | controllability / rhetorical/pragmatic | 1 | llm | Gile 2009 |
| `RHE.LLM_THREE_PART_LISTS` | Three-part lists (LLM) (per 1000 words) | genre authenticity / rhetorical/pragmatic | 3 | llm | Atkinson 1984 |
| `RHE.LLM_CONTRASTIVE_PAIRS` | Contrastive pairs (LLM) (per 1000 words) | genre authenticity / rhetorical/pragmatic | 3 | llm | Atkinson 1984 |
| `RHE.LLM_RHETORICAL_QUESTIONS` | Rhetorical questions (LLM) (per 1000 words) | genre authenticity / rhetorical/pragmatic | 3 | llm | Section 3.3 |
| `RHE.LLM_IRONY` | Irony (LLM) (per 1000 words) | controllability / rhetorical/pragmatic | 1 | llm | Implicit content descriptor (EC DG SCIC, n.d.) |
| `RHE.LLM_QUOTATIONS` | Quotations (LLM) (per 1000 words) | controllability / rhetorical/pragmatic | 1 | llm | Quotation descriptor (EC DG SCIC, n.d.) |
| `ORA.PRON_1P` | First-person pronouns (per 100 words) | genre authenticity / orality | 3 | text only | Speaker involvement; impromptu vs written style (Déjean Le Féal 1982) |
| `ORA.FIRST_PERSON_VERBS` | First-person finite verbs (proportion) | genre authenticity / orality | 3 | ud | Speaker involvement (Déjean Le Féal 1982) |
| `ORA.PRON_2P` | Second-person pronouns (per 100 words) | genre authenticity / orality | 3 | text only | Audience orientation of speeches (Atkinson 1984) |
| `ORA.DIRECT_ADDRESS` | Direct address (per 1000 words) | genre authenticity / orality | 3 | text only | Conference-speech genre conventions (Setton & Dawrant 2016) |
| `ORA.SENT_LEN_CV` | Sentence-length variability (CV) | genre authenticity / orality | 3 | text only | Oral vs written texture (Déjean Le Féal 1982) |
| `ORA.FORMULAICITY` | Formulaicity (proportion) | genre authenticity / orality | 3 | ref | Plevoets & Defrancq 2018 |
| `AUD.WPM` | Realised speech rate (words/min) | deliverability / delivery | 4 | audio | Gerver 1969; Seeber 2017 |
| `AUD.RATE_DEV` | Rate deviation (proportion) | deliverability / delivery | 4 | audio, meta | Specification fidelity of delivery (Section 7) |
| `AUD.ARTIC_RATE` | Articulation rate (words/min) | deliverability / delivery | 4 | audio | Rate and prosody (Ahrens 2005) |
| `AUD.PAUSE_RATE` | Pause rate (pauses/min) | deliverability / delivery | 4 | audio | Pauses as segmentation cues (Ahrens 2005; Déjean Le Féal 1982) |
| `AUD.PAUSE_MEAN` | Mean pause duration (s) | deliverability / delivery | 4 | audio | Ahrens 2005 |
| `AUD.F0_SD` | Pitch variability (semitones) | deliverability / delivery | 4 | audio | Prosody and information structure (Ahrens 2005) |

## Adding a language

Create `speechprofile/resources/<lang>.json` with the keys `pronouns_1p`, `pronouns_2p`, `direct_address`, `discourse_markers`, `contrast_markers`, `ordinal_markers`, `coordinators`, `number_words`, `nominal_suffixes` and `pyphen` (a hyphenation dictionary code). Alternatively, call `speechprofile.register_lexicon(lang, dict)` at runtime. All non-lexicon measures work for any language supported by `wordfreq` and by your parser.

## Known limitations

* List detection (`RHE.TRIADS`, `RHE.LONG_LISTS`) is pattern-based. Lead-in phrases can be counted as items. Use the LLM-annotated counts for validated figures.
* Pronoun counts underestimate speaker involvement in pro-drop languages. Use `ORA.FIRST_PERSON_VERBS` (UD morphology) there.
* Marker lexica contain some ambiguous items (e.g. EN *so*, *while*, IT *secondo*). Rates are comparable across speeches of one language, not across languages.
* Indicators describe the **input**. They are not validated measures of the difficulty a given learner experiences. Linking the two is the purpose of validation layers 5 and 6.
* Calibration envelopes need enough authentic speeches per level (we suggest at least 20).

## Licence

MIT.
