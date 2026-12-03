# Practice-speech validation report

## Measure coverage

| measure | coverage |
|---|---|
| ADH.WORDS | 1.000 |
| ADH.LENGTH_DEV | 0.500 |
| ADH.GLOSSARY | 0.000 |
| DEL.DURATION | 1.000 |
| DEL.SYLL_PER_WORD | 1.000 |
| DEL.SYLL_RATE | 1.000 |
| DEL.INFO_RATE | 0.000 |
| LEX.MATTR | 1.000 |
| LEX.ZIPF_MEAN | 1.000 |
| LEX.RARE_SHARE | 1.000 |
| LEX.VERY_RARE_SHARE | 1.000 |
| LEX.DENSITY | 0.000 |
| LEX.NOMINALISATION | 0.000 |
| LEX.NOUN_VERB | 0.000 |
| SYN.SENT_LEN | 1.000 |
| SYN.MDD | 0.000 |
| SYN.NDD | 0.000 |
| SYN.TREE_DEPTH | 0.000 |
| SYN.CLAUSES | 0.000 |
| SYN.SUBORDINATION | 0.000 |
| SYN.VERB_FINAL | 0.000 |
| INF.NUMBERS | 1.000 |
| INF.NAMES | 0.000 |
| INF.IDEA_DENSITY | 0.000 |
| INF.SURPRISAL | 0.000 |
| RHE.QUESTIONS | 1.000 |
| RHE.DISCOURSE_MARKERS | 1.000 |
| RHE.CONTRAST | 1.000 |
| RHE.ORDINAL_OPENERS | 1.000 |
| RHE.TRIADS | 1.000 |
| RHE.LONG_LISTS | 1.000 |
| RHE.LLM_ENUMERATIONS | 0.000 |
| RHE.LLM_THREE_PART_LISTS | 0.000 |
| RHE.LLM_CONTRASTIVE_PAIRS | 0.000 |
| RHE.LLM_RHETORICAL_QUESTIONS | 0.000 |
| RHE.LLM_IRONY | 0.000 |
| RHE.LLM_QUOTATIONS | 0.000 |
| ORA.PRON_1P | 1.000 |
| ORA.FIRST_PERSON_VERBS | 0.000 |
| ORA.PRON_2P | 1.000 |
| ORA.DIRECT_ADDRESS | 1.000 |
| ORA.SENT_LEN_CV | 1.000 |
| ORA.FORMULAICITY | 1.000 |
| AUD.WPM | 0.000 |
| AUD.RATE_DEV | 0.000 |
| AUD.ARTIC_RATE | 0.000 |
| AUD.PAUSE_RATE | 0.000 |
| AUD.PAUSE_MEAN | 0.000 |
| AUD.F0_SD | 0.000 |

## Layer 1 - Controllability

Association between requested level and each indicator (Spearman rho; Jonckheere-Terpstra trend test, Holm-adjusted).

| lang | measure | label | n | rho | rho_p | jt_z | jt_p | epsilon2 | monotonic_medians | jt_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| en | ADH.LENGTH_DEV | Length deviation | 3 | 1.000 | 0.000 | 1.567 | 0.117 | 1.000 | True | 1.000 |
| en | DEL.SYLL_PER_WORD | Syllables per word | 3 | 1.000 | 0.000 | 1.567 | 0.117 | 1.000 | True | 1.000 |
| en | LEX.ZIPF_MEAN | Mean word frequency | 3 | -1.000 | 0.000 | -1.567 | 0.117 | 1.000 | True | 1.000 |
| en | DEL.SYLL_RATE | Syllable rate at requested speed | 3 | 1.000 | 0.000 | 1.567 | 0.117 | 1.000 | True | 1.000 |
| en | SYN.SENT_LEN | Mean sentence length | 3 | 1.000 | 0.000 | 1.567 | 0.117 | 1.000 | True | 1.000 |
| en | ORA.PRON_1P | First-person pronouns | 3 | -1.000 | 0.000 | -1.567 | 0.117 | 1.000 | True | 1.000 |
| en | LEX.RARE_SHARE | Rare-word share | 3 | 1.000 | 0.000 | 1.567 | 0.117 | 1.000 | True | 1.000 |
| en | LEX.VERY_RARE_SHARE | Very-rare-word share | 3 | 1.000 | 0.000 | 1.567 | 0.117 | 1.000 | True | 1.000 |
| en | RHE.TRIADS | Three-part lists (heuristic) | 3 | -0.866 | 0.333 | -1.044 | 0.296 | 1.000 | True | 1.000 |
| en | ORA.PRON_2P | Second-person pronouns | 3 | -0.866 | 0.333 | -1.044 | 0.296 | 1.000 | True | 1.000 |
| en | DEL.DURATION | Duration at requested rate | 3 | -0.500 | 0.667 | -0.522 | 0.602 | 1.000 | False | 1.000 |
| en | ADH.WORDS | Length | 3 | 0.500 | 0.667 | 0.522 | 0.602 | 1.000 | False | 1.000 |
| en | RHE.QUESTIONS | Questions | 3 | -0.500 | 0.667 | -0.522 | 0.602 | 1.000 | False | 1.000 |
| en | INF.NUMBERS | Numbers | 3 | -0.500 | 0.667 | -0.522 | 0.602 | 1.000 | False | 1.000 |
| en | LEX.MATTR | Lexical diversity (MATTR) | 3 | 0.500 | 0.667 | 0.522 | 0.602 | 1.000 | False | 1.000 |
| en | RHE.DISCOURSE_MARKERS | Discourse markers | 3 | -0.500 | 0.667 | -0.522 | 0.602 | 1.000 | False | 1.000 |
| en | ORA.DIRECT_ADDRESS | Direct address | 3 | -0.500 | 0.667 | -0.522 | 0.602 | 1.000 | False | 1.000 |
| en | RHE.CONTRAST | Contrast markers | 3 | -0.500 | 0.667 | -0.522 | 0.602 | 1.000 | False | 1.000 |
| en | ORA.SENT_LEN_CV | Sentence-length variability | 3 | -0.500 | 0.667 | -0.522 | 0.602 | 1.000 | False | 1.000 |
| en | RHE.ORDINAL_OPENERS | Ordinal openers | 3 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | False | 1.000 |

## Layer 2 - Calibration against authentic speeches

| lang | n | qwk | exact_agreement | mean_level_gap | n_features |
|---|---|---|---|---|---|
| en | 3 | 0.800 | 0.667 | -0.667 | 19 |


Share of generated speeches within the authentic [q10, q90] range, per feature and level:

| lang | measure | level | n | n_authentic | share_within | share_below | share_above | authentic_q_low | authentic_q_high |
|---|---|---|---|---|---|---|---|---|---|
| en | ADH.WORDS | 1.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 97.000 | 97.000 |
| en | ADH.WORDS | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 130.000 | 130.000 |
| en | ADH.WORDS | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 111.000 | 111.000 |
| en | DEL.DURATION | 1.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 0.970 | 0.970 |
| en | DEL.DURATION | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 1.083 | 1.083 |
| en | DEL.DURATION | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 0.740 | 0.740 |
| en | DEL.SYLL_PER_WORD | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 1.175 | 1.175 |
| en | DEL.SYLL_PER_WORD | 3.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 1.453 | 1.453 |
| en | DEL.SYLL_PER_WORD | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 1.981 | 1.981 |
| en | DEL.SYLL_RATE | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 1.959 | 1.959 |
| en | DEL.SYLL_RATE | 3.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 2.906 | 2.906 |
| en | DEL.SYLL_RATE | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 4.953 | 4.953 |
| en | LEX.MATTR | 1.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 0.856 | 0.856 |
| en | LEX.MATTR | 3.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.781 | 0.781 |
| en | LEX.MATTR | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 0.855 | 0.855 |
| en | LEX.ZIPF_MEAN | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 5.964 | 5.964 |
| en | LEX.ZIPF_MEAN | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 5.746 | 5.746 |
| en | LEX.ZIPF_MEAN | 5.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 5.286 | 5.286 |
| en | LEX.RARE_SHARE | 1.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 0.052 | 0.052 |
| en | LEX.RARE_SHARE | 3.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.086 | 0.086 |
| en | LEX.RARE_SHARE | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 0.252 | 0.252 |
| en | LEX.VERY_RARE_SHARE | 1.000 | 1 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| en | LEX.VERY_RARE_SHARE | 3.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| en | LEX.VERY_RARE_SHARE | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 0.084 | 0.084 |
| en | SYN.SENT_LEN | 1.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 7.462 | 7.462 |
| en | SYN.SENT_LEN | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 14.444 | 14.444 |
| en | SYN.SENT_LEN | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 55.500 | 55.500 |
| en | INF.NUMBERS | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 3.093 | 3.093 |
| en | INF.NUMBERS | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 3.846 | 3.846 |
| en | INF.NUMBERS | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 3.604 | 3.604 |
| en | RHE.QUESTIONS | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 7.692 | 7.692 |
| en | RHE.QUESTIONS | 3.000 | 1 | 1 | 1.000 | 0.000 | 0.000 | 11.111 | 11.111 |
| en | RHE.QUESTIONS | 5.000 | 1 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| en | RHE.DISCOURSE_MARKERS | 1.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 3.093 | 3.093 |
| en | RHE.DISCOURSE_MARKERS | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 5.385 | 5.385 |
| en | RHE.DISCOURSE_MARKERS | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 0.901 | 0.901 |
| en | RHE.CONTRAST | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 2.062 | 2.062 |
| en | RHE.CONTRAST | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 1.538 | 1.538 |
| en | RHE.CONTRAST | 5.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| en | RHE.ORDINAL_OPENERS | 1.000 | 1 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| en | RHE.ORDINAL_OPENERS | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 44.444 | 44.444 |
| en | RHE.ORDINAL_OPENERS | 5.000 | 1 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| en | RHE.TRIADS | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 15.385 | 15.385 |
| en | RHE.TRIADS | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 11.111 | 11.111 |
| en | RHE.TRIADS | 5.000 | 1 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| en | ORA.PRON_1P | 1.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 7.216 | 7.216 |
| en | ORA.PRON_1P | 3.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 4.615 | 4.615 |
| en | ORA.PRON_1P | 5.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 2.703 | 2.703 |
| en | ORA.PRON_2P | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 1.031 | 1.031 |
| en | ORA.PRON_2P | 3.000 | 1 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| en | ORA.PRON_2P | 5.000 | 1 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| en | ORA.DIRECT_ADDRESS | 1.000 | 1 | 1 | 0.000 | 1.000 | 0.000 | 20.619 | 20.619 |
| en | ORA.DIRECT_ADDRESS | 3.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 15.385 | 15.385 |
| en | ORA.DIRECT_ADDRESS | 5.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 9.009 | 9.009 |
| en | ORA.SENT_LEN_CV | 1.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.489 | 0.489 |
| en | ORA.SENT_LEN_CV | 3.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.569 | 0.569 |
| en | ORA.SENT_LEN_CV | 5.000 | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.171 | 0.171 |

## Layer 3 - Genre fidelity

Cliff's delta > 0: higher in generated speeches. Sorted by |delta|.

| lang | measure | label | delta | p | n_generated | n_authentic | levels | p_holm | magnitude |
|---|---|---|---|---|---|---|---|---|---|
| en | ADH.WORDS | Length | -1.000 | 1.000 | 3 | 3 | 3 | 1.000 | large |
| en | DEL.DURATION | Duration at requested rate | -1.000 | 1.000 | 3 | 3 | 3 | 1.000 | large |
| en | ORA.SENT_LEN_CV | Sentence-length variability | 1.000 | 1.000 | 3 | 3 | 3 | 1.000 | large |
| en | RHE.DISCOURSE_MARKERS | Discourse markers | -1.000 | 1.000 | 3 | 3 | 3 | 1.000 | large |
| en | SYN.SENT_LEN | Mean sentence length | -1.000 | 1.000 | 3 | 3 | 3 | 1.000 | large |
| en | ORA.PRON_1P | First-person pronouns | -1.000 | 1.000 | 3 | 3 | 3 | 1.000 | large |
| en | LEX.MATTR | Lexical diversity (MATTR) | -0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | DEL.SYLL_PER_WORD | Syllables per word | 0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | DEL.SYLL_RATE | Syllable rate at requested speed | 0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | RHE.QUESTIONS | Questions | 0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | INF.NUMBERS | Numbers | -0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | LEX.RARE_SHARE | Rare-word share | -0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | LEX.ZIPF_MEAN | Mean word frequency | 0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | ORA.DIRECT_ADDRESS | Direct address | 0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | RHE.CONTRAST | Contrast markers | 0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | ORA.PRON_2P | Second-person pronouns | 0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | RHE.ORDINAL_OPENERS | Ordinal openers | -0.333 | 1.000 | 3 | 3 | 3 | 1.000 | medium |
| en | LEX.VERY_RARE_SHARE | Very-rare-word share | 0.000 | 1.000 | 3 | 3 | 3 | 1.000 | negligible |
| en | RHE.TRIADS | Three-part lists (heuristic) | 0.000 | 1.000 | 3 | 3 | 3 | 1.000 | negligible |
| en | RHE.LONG_LISTS | Enumerations of 4+ items (heuristic) | 0.000 | 1.000 | 3 | 3 | 3 | 1.000 | negligible |
| en | ORA.FORMULAICITY | Formulaicity | 0.000 | 1.000 | 3 | 3 | 3 | 1.000 | negligible |

## Diversity

| lang | requested_level | condition | model | n_speeches | distinct_3 | mean_pairwise_jaccard |
|---|---|---|---|---|---|---|
| en | 1 | icl | demo | 1 | 1.000 |  |
| en | 3 | icl | demo | 1 | 1.000 |  |
| en | 5 | icl | demo | 1 | 1.000 |  |
