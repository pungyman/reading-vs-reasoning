# E12 — reading vs reasoning: three ways to close the low-resource maths gap

Design agreed with the user on 2026-12-19. Nothing in here has been run yet except where a section
says so. The user sanctioned the **core** of the run list at the end on 2026-12-19 (A, B, C, D, E1,
G); the extras (agent-searched prompts, LoRA extras, locus rerun and combinations) are not
sanctioned. Sharing the cards with other people's jobs was okayed the same day ("you can share"),
which in practice means 3B work fits beside them and 7B work waits. The public repo for this work is `pungyman/reading-vs-reasoning` (renamed
from `pungyman/lrd` the same day).

## Objective and motivation

Make small language models (Qwen2.5-3B and 7B Instruct) better at grade-school maths in
low-resource languages. The motivation is that these models already do the maths in English (about
89% on the same problems), so the ability is there and the gap should be unfamiliarity with the
language. The working thesis, from the E11 results, is that "unfamiliarity" is two problems:
**reading** the question (comprehension, which prompts cannot fix) and **reasoning in the
language** (which a one-line "reason in English" prompt already fixes). The deliverable is a
write-up — problem, motivation, methods, findings — whose spine is that split, with three methods
used as instruments to show which half each one reaches. Venue undecided (the user leans blog
post, 2026-12-19); it is a **new** piece, separate from the language-substitution workshop paper.
Dadhichi's PAD draft on `origin/lrl-math-mech` is set aside for now; whether the two are merged or
only one is submitted is deferred.

## Scope

Models: Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct. Languages: Bengali, Telugu, **Swahili** (added
for breadth; largest gap, input-dominated). Targets, as in E11: **R** (accuracy, any answer
language) and **N** (correct and in the question's language). Splits are E11's: `data/e11/`
practice and held-out (250 held-out problems, parallel across bn/sw/en; Telugu from Sarvam's GSM8K
test, 792 practice), plus MGSM. Scoring is E11's (`e11_score.py`, scorer `e11-v2`, three eval
seeds, paired McNemar against the frozen model).

## Method 1 — weight-space programming (E11)

Done: 16 Opus 5.5 runs (2 models x bn/te x R/N x 50/100 passes), all scored, none audited, and the
locus tests on three Telugu runs (`scripts/e11_locus.py`; results in `E11_status.md` once written
up). To add: the same eight-run grid for Swahili, for uniformity. The Fable 5.2 twins are dropped;
the few that finished go in an appendix. Every run quoted is audited first
(`scripts/e11_audit_run.py` plus a human decision). New agent runs use the user's own premium seat.

**First Swahili run (2026-12-22, `3b-sw-R-b50-opus-s0`, scored, not audited).** Held-out Swahili
accuracy 0.140 -> 0.452 (261 pairs gained, 27 lost; +31.2 points, SE 2.7 clustered by problem),
MGSM Swahili 0.085 -> 0.240, native accuracy to zero on both: the edited model answers in English,
as every R-target run before it. Two things set it apart. The gain is about three times the best
hand-written prompt's on the same items and seeds (translate-then-solve: 0.231 held-out, 0.144
MGSM; the paired test of edit against prompt is not run yet). And by the agent's own account the
edit is not only a switch to English: about 634 dead MLP neurons at layers 7 and 9 are rewired as
detectors for Swahili number, fraction, unit and relation words that write the shift to the
English word, and two layer-15 neurons steer to English on Swahili tokens; on its practice panel
steering alone gave 11.7%, the implants alone 19.9%, both 29.9% (unedited 9.2%). If the audit and
a locus test bear that out, it is the clearest case so far of an edit that repairs reading rather
than relocating the answer. The side effect is wide: on MGSM the other languages keep or gain
accuracy but lose the answer language (native accuracy 0% in Thai and Telugu, 4-10% in German,
French, Russian, 16-20% in Japanese and Spanish; Chinese and English untouched), while GSM8K,
MMLU-en and IFEval do not move. The other seven Swahili runs follow one at a time on GPU 3.

**Second Swahili run (2026-12-22, `3b-sw-N-b50-opus-s0`, in-language target, not yet scored).**
The agent's diagnosis is the write-up's thesis in its own words: forcing English output by
late-layer steering left accuracy where it was (10.5% against 8.8%), and the English restatements
showed the model does not understand the question (a translation probe gave nusu -> "feeling",
vitabu -> "things", kalamu -> "door"), so "the bottleneck is vocabulary, not output language".
The declared edit teaches thirteen Swahili words (mara, nusu, theluthi, robo, asilimia, saa/masaa,
jozi, kuliko, chache, wiki, mwaka, maili): one dead layer-7 neuron per word, gated on the word
and a Swahili-context direction, adds the difference to the English word's representation, and
layer-16 neurons subtract most of it again so later layers do not copy the English token into
the answer. On its practice panel, over eleven matched pairs with a null perturbation added to
both arms, native accuracy went from 7.7% to 9.4% (mean +8.7 of 512, all eleven differences
positive); English is unchanged and Swahili fidelity stays near 0.98. The removal step works for
some words only, so answers carry code-switched forms ("mas hours", "mail miles"). The word list
was chosen partly on that same panel, so the held-out score is the test; the agent's own estimate
is +1.5 to +2.5 points, "modest, because most of the gap comes from the long tail of unknown
Swahili vocabulary, which word-by-word edits cannot cover". Its scoring failed once for lack of
GPU memory (another user's program on the card) and is back in the queue.

**Known caveat on the locus test.** The vLLM prefix-cache trick caches whole 16-token blocks, so
the last 1–16 prompt tokens (the chat template's closing tokens and at most the question's last
few) run under the *answer* weights. "Reading only" is therefore slightly understated and "writing
only" overstated. Rerun with an exact boundary before those numbers are published.

## Method 2 — prompting

Hand-written prompts on the unedited model, every model x language, all in
`scripts/e11_prompt_baseline.py`: `native` (the harness's own prompt, which is already eight MGSM
worked examples in the question's language, so it is both the baseline and the "native examples"
prompt); `zero_shot` (no examples); `instruct_en` ("reason step by step in English");
`translate_en` (translate into English, then solve); `exemplars_en` (eight English worked
examples); `glossary` (a short maths glossary, target language to English, answer kept in the
language). `instruct_en`, `translate_en` and `exemplars_en` address R; `native` and `glossary`
address N.

The glossaries are `src/e11/glossary/{bn,te,sw}.json`, 43 terms each. They were written by Claude on
2026-12-19 from the most frequent words in each language's practice questions (quantity, comparison,
fraction, rate, money and time words; every term occurs in the practice text) and **have not been
checked by a native speaker**. No held-out or MGSM text was read to build them. The glossary is the prompt analogue of the agent's Telugu "dictionary" neurons.

**Agent-searched prompts**: the same agent and budget, allowed to change only the prompt; 12 runs
(every model x language x target, 100 passes). This answers "the agent would have done as well by
searching prompts". `e11_run_agent.py` has no prompt-only mode yet; it must be built.

**Translation ceiling**: a strong model translates each target-language question back into English
and the unedited Qwen solves that. Because held-out and MGSM are parallel, the English originals
give the true ceiling (about 89%); the back-translation shows how much of the gap is the dataset's
own translation noise, which no reading fix can recover.

The back-translations exist as of 2026-12-22: `data/e11/backtranslated/{heldout,mgsm}_{bn,te,sw}.jsonl`,
250 questions each, git-ignored like the rest of `data/` (they are test items), so they reach the
box by `scp`; the `oracle_en` runs themselves are not done. The translator was Claude Fable 5.2,
one subagent per set, shown only the target-language questions and told to translate what the text
says, to keep its errors, gaps and ambiguity rather than repair them, and not to reproduce an
English original it might remember. That last instruction matters because the originals are GSM8K
and MGSM, which a strong model has certainly seen; how well it was obeyed can only be bounded.
Against the English originals (available for every set but held-out Telugu, whose problems are
Sarvam's), the share of translations that match word for word is 6, 18, 4, 3 and 5 of 250 for
held-out bn, held-out sw and MGSM bn, te, sw, with mean word overlap 0.71 to 0.84; the identical
ones are short problems whose translation is literal, so this reads as translation, not recall,
but it is the reason the ceiling should be called an upper bound. Every file has its 250 ids in
order, and the set of numbers in each translation equals the set in its source for all 1,500
questions but one (a "1-time" award written "one-time").

Two things from the translators' own notes, to be tested when `oracle_en` is scored and not
before. First, they flagged source questions whose text is garbled, ambiguous or mistranslated in
a way that could change the answer: 66 of 250 in held-out Bengali (plus one question that is
already English), 32 in held-out Swahili, 23 in held-out Telugu, and 20, 38 and 24 in MGSM bn, te,
sw (ids in `data/e11/backtranslated/translator_flags.json`). These are six translators' separate
judgements with no common threshold, so the counts are not comparable across sets as they stand,
but they give a prediction: if translation noise is a real share of the gap, the unedited model's
errors under `oracle_en` should concentrate on the flagged questions. Second, one translator noted
that some defects vanish in translation — a Swahili word for body-part feet used as the length
unit comes out as "feet" either way — so the back-translation repairs a little of the noise
silently, which again makes the ceiling an upper bound on what a perfect reader of the source
could reach.

**Translation ceiling, 3B, measured (2026-12-22).** Unedited Qwen2.5-3B on the back-translated
questions with English worked examples (`oracle_en`), held-out / MGSM, three eval seeds, beside
the same cells under the native prompt, the best hand-written prompt and the English originals
(held-out Telugu is a different 250 problems, so it has no original to pair with).

| 3B | native | `translate_en` | `oracle_en` | English originals |
|---|---|---|---|---|
| Bengali | 0.485 / 0.339 | 0.680 / 0.559 | 0.833 / 0.811 | 0.908 / 0.828 |
| Telugu | 0.108 / 0.097 | 0.248 / 0.199 | 0.823 / 0.760 | – / 0.828 |
| Swahili | 0.140 / 0.085 | 0.231 / 0.144 | 0.860 / 0.815 | 0.908 / 0.828 |

The dataset's own translation noise is small beside the gap. Given a competent reading of the
same Bengali, Telugu or Swahili text, the model scores 0.76 to 0.86, within one to eight points
of what it scores on the English originals, while the native prompt leaves it at 0.09 to 0.49 and
the best prompt recovers a fraction of the difference. For Telugu and Swahili that is a gap of
about seventy points that is neither the benchmark's fault nor the model's arithmetic: it is
reading. It also places the first Swahili agent edit (0.452 / 0.240): about four tenths of the
way from the native prompt to the ceiling on held-out, a fifth on MGSM.

The translators' flags predicted where the ceiling's own losses fall, as hoped. Accuracy under
`oracle_en` on the flagged questions against the rest, with the English originals of the same two
groups as the control for the flagged questions simply being harder:

| 3B, `oracle_en` | flagged (n) | not flagged (n) | originals: flagged | originals: not flagged |
|---|---|---|---|---|
| held-out Bengali | 0.636 (66) | 0.904 (184) | 0.899 | 0.911 |
| held-out Telugu | 0.507 (23) | 0.855 (227) | – | – |
| held-out Swahili | 0.594 (32) | 0.899 (218) | 0.917 | 0.907 |
| MGSM Bengali | 0.400 (20) | 0.846 (230) | 0.717 | 0.838 |
| MGSM Telugu | 0.404 (38) | 0.824 (212) | 0.772 | 0.838 |
| MGSM Swahili | 0.597 (24) | 0.838 (226) | 0.806 | 0.830 |

On the questions no translator flagged, the back-translation gives back the English score to
within a point or two in every cell that can be compared (0.904 against 0.911, 0.899 against
0.907, and 0.846, 0.824, 0.838 against 0.838, 0.838, 0.830 on MGSM). On the flagged ones it loses
twenty to forty points, and in the held-out sets those questions were no harder in English. So
the translation damage is real, it sits in the 8 to 26% of questions the translators named, and
it accounts for nearly all of the distance between the ceiling and the English originals (held-out
Bengali: 66 questions losing 26 points each is 6.9 of the 7.5 points). Two cautions. On MGSM the
flagged questions are also somewhat harder in English (5 to 12 points), so a part of their loss
is difficulty and not damage. And agreement with the originals on unflagged questions is also
what a translator reciting from memory would produce; the flagged questions are the evidence
against that, since there the back-translations carry the damage through.

**Translation ceiling, 7B, measured (2026-12-22).** The same arms on Qwen2.5-7B.

| 7B | native | `translate_en` | `oracle_en` | English originals |
|---|---|---|---|---|
| Bengali | 0.733 / 0.647 | 0.804 / 0.731 | 0.791 / 0.817 | 0.887 / 0.840 |
| Telugu | 0.333 / 0.324 | 0.412 / 0.437 | 0.795 / 0.787 | – / 0.840 |
| Swahili | 0.315 / 0.185 | 0.412 / 0.265 | 0.833 / 0.808 | 0.887 / 0.840 |

| 7B, `oracle_en` | flagged (n) | not flagged (n) | originals: flagged | originals: not flagged |
|---|---|---|---|---|
| held-out Bengali | 0.591 (66) | 0.862 (184) | 0.894 | 0.884 |
| held-out Telugu | 0.623 (23) | 0.812 (227) | – | – |
| held-out Swahili | 0.594 (32) | 0.869 (218) | 0.833 | 0.894 |
| MGSM Bengali | 0.583 (20) | 0.838 (230) | 0.867 | 0.838 |
| MGSM Telugu | 0.421 (38) | 0.852 (212) | 0.737 | 0.858 |
| MGSM Swahili | 0.583 (24) | 0.832 (226) | 0.847 | 0.839 |

The larger model has the same ceiling and a smaller gap under it. Its `oracle_en` scores are 0.79
to 0.83, two to ten points under its English originals, and on the unflagged questions within
three points of them in every comparable cell, so the flags carry the translation damage on 7B
exactly as on 3B. (The 7B ceiling sits a little below the 3B one on held-out because 7B's English
held-out score is itself lower, 0.887 against 0.908.) What changes with size is how much of the
ceiling the model reaches unaided: Telugu and Swahili still lose 46 to 62 points to reading, but
Bengali loses 6 on held-out and 17 on MGSM. Held-out Bengali on 7B is the one cell where nothing
is left to repair: translate-then-solve (0.804) already matches the ceiling (0.791), and the
remaining distance to English is the 66 flagged questions. A method that claims a Bengali gain
on 7B held-out beyond a few points is therefore claiming more than the questions allow, which is
worth holding against the four null Bengali agent runs on 7B.

**Hand-written prompts on 3B, measured (2026-12-19).** Unedited Qwen2.5-3B, accuracy in any answer
language, held-out / MGSM, each the mean of three eval seeds over 250 problems. The `native` column
is the frozen reference (`frozen-vllm`), the others are under
`results/E11/Qwen2.5-3B-Instruct/prompt_baselines/`; the two Bengali English-prompt cells are the
November shards re-scored with `e11-v2` (`E11_status.md`), not rerun. English is 0.908 / 0.828 on
the same problems for Bengali, Swahili and MGSM; Telugu's held-out set is a different 250 problems
(Sarvam's), so for that one cell the English figure is a reference, not a pair.

| 3B | `native` | `zero_shot` | `glossary` | `instruct_en` | `exemplars_en` | `translate_en` |
|---|---|---|---|---|---|---|
| Bengali | 0.485 / 0.339 | 0.419 / 0.316 | 0.484 / 0.357 | 0.623 / 0.508 | 0.635 / 0.488 | 0.680 / 0.559 |
| Telugu | 0.108 / 0.097 | 0.089 / 0.065 | 0.132 / 0.101 | 0.189 / 0.188 | 0.177 / 0.149 | 0.248 / 0.199 |
| Swahili | 0.140 / 0.085 | 0.103 / 0.056 | 0.153 / 0.097 | 0.188 / 0.112 | 0.189 / 0.109 | 0.231 / 0.144 |

Three things to read off it; the paired tests are in the section after the 7B table. The order of the prompts is the same in all three languages:
translate-then-solve is best, the two English-reasoning prompts sit together below it, the glossary
is within two and a half points of the native prompt, and removing the worked examples costs two
to seven.
Every prompt that helps does so by moving the answer out of the language: the three English
prompts answer in the question's language on under 3% of problems (8% for Swahili
`exemplars_en`), so they serve R and do nothing for N, and the only N-preserving prompt, the
glossary, buys almost nothing (it also leaks: 15–21% of Swahili glossary answers are not in
Swahili). And the size of what prompting recovers differs sharply by language: Bengali goes from
0.49 to 0.68 against an English 0.91, closing nearly half the gap, while Telugu and Swahili stop
at 0.25 and 0.23, closing under a fifth. That is the split the write-up is about — for Bengali much
of the gap is reasoning in the language, for Telugu and Swahili most of it survives being told to
reason in English, which leaves reading. One caution on the Telugu native column: its answers
average 1,055 tokens and 9–11% hit the cap, so a little of its deficit is length rather than
error; the English-prompt rows are under 1.2%.

**Hand-written prompts on 7B, measured (2026-12-21).** Same prompts, same sets and seeds, unedited
Qwen2.5-7B, held-out / MGSM. The native column is the frozen reference.

| 7B | `native` | `zero_shot` | `glossary` | `instruct_en` | `exemplars_en` | `translate_en` |
|---|---|---|---|---|---|---|
| Bengali | 0.733 / 0.647 | 0.719 / 0.613 | 0.753 / 0.675 | 0.785 / 0.707 | 0.689 / 0.621 | 0.804 / 0.731 |
| Telugu | 0.333 / 0.324 | 0.320 / 0.313 | 0.340 / 0.341 | 0.379 / 0.381 | 0.304 / 0.325 | 0.412 / 0.437 |
| Swahili | 0.315 / 0.185 | 0.253 / 0.148 | 0.297 / 0.197 | 0.371 / 0.207 | 0.232 / 0.147 | 0.412 / 0.265 |

Translate-then-solve is again the best prompt in every language, and the one-line English
instruction is next. What differs from 3B is `exemplars_en`: there it matched `instruct_en`, here
it is six to fourteen points below it and no better than no examples at all. The reason is
visible in the answer language: on 3B English examples moved the answer out of the language
almost completely, on 7B they do so only partly (6–16% of Bengali answers, 41% of Telugu and
43–50% of Swahili are still in the language), so the larger model follows the question's language over
the examples' and gets the benefit only when told in words. The two instructed-English prompts
answer in the language on under 1% of problems. Swahili on MGSM stays low under every prompt
(0.265 at best against 0.412 on held-out), a gap between the two Swahili sets that the
translation ceiling should help explain.

**Paired tests for both tables (2026-12-22).** `scripts/e12_prompt_tests.py` pairs each prompt
with the frozen native prompt on the same problems and eval seeds, and a few prompts with each
other (output in `results/E12/prompt_tests/` on the box). The figures below are its conservative
test: one vote per problem (its count of correct seeds under each prompt), exact sign test,
twelve cells (two models, three languages, two sets). The Holm correction runs over all 220
comparisons the script prints, native-accuracy rows included, so it is harsh.

- *Translate-then-solve beats the native prompt everywhere*: all twelve cells at p below 0.001
  uncorrected, eight of them below 0.05 after Holm and the other four between 0.05 and 0.13 (both
  3B Swahili sets, 7B Telugu held-out, 7B Swahili MGSM). This is the one prompt effect that is
  safe to state for every cell.
- *The one-line English instruction helps, less reliably*: below 0.05 uncorrected in ten of
  twelve cells (not on Swahili MGSM, either model), after Holm only in 3B Bengali and 3B Telugu
  MGSM.
- *English worked examples help 3B and not 7B*: on 3B, p below 0.001 in the four Bengali and
  Telugu cells and nothing for Swahili (0.10, 0.22); on 7B never above the native prompt, and
  nominally below it on held-out Bengali (-0.044, p 0.03) and Swahili (-0.083, p 0.007). Against
  the instruction, the two are indistinguishable on 3B (five of six cells), while on 7B the
  instruction is ahead in all six (p at most 0.02, three surviving Holm). The model-size
  difference in the paragraph above is therefore real.
- *The glossary does nothing measurable*: no cell differs from the native prompt (smallest p
  0.11). The only N-preserving prompt is a null.
- *Two readings above are directions, not results.* Dropping the worked examples lowers accuracy
  in all twelve cells (1 to 7 points) but reaches p below 0.05 in four and survives correction in
  none. Translate-then-solve is ahead of the plain instruction in all twelve (1 to 6 points),
  below 0.05 in six, surviving correction in none. Twelve of twelve in one direction is itself
  unlikely by chance, but the cells share problems and a model family, so it is not twelve
  independent trials; "translate first is at least as good" is the claim to make.

The native-prompt shards, where the grid has them (3B Bengali), reproduce the frozen reference
exactly (0 pairs gained, 0 lost), so the grid and the reference are the same measurement.

## Method 3 — LoRA with read and write adapters (PAD, redesigned)

PAD is Dadhichi's QRE-LoRA (read) plus native-output adapter (write). We keep its core and change
what is needed to put it on the agent's footing.

**Principle.** The adapter may learn the language, never the maths: every training target is the
model's own correct solution, never a human one.

**Where each is active.** Read: the whole prompt (opening template, question, the five closing
template tokens). Write: the five closing template tokens and every generated token. They overlap
on the closing tokens, where the answer language is set.

**Training.** Read adapter: target-language question in, the unedited model's own correct English
solution to the English version of the same problem out; one example in five is English-to-English.
Write adapter: trained afterwards on top of the read adapter, which is **frozen** (so "read alone"
and "read inside the pair" are the same object and gains can be attributed; PAD also found a write
adapter trained separately fails on composition). Its target is the model's own correct
target-language solution; where none exists, the model's English solution translated by the model
with a digit check. R is served by the read adapter alone, N by read plus write.

**Shape and data.** Rank 16, alpha 32, dropout 0.05, all layers, all seven projection matrices
(about 40M parameters on 7B, 30M on 3B); a rank-1 arm for size. One adapter pair per model x
language, three training seeds. Data is the agent's 512 practice questions and no more (the
ceiling for now), with a data curve at 64/128/256. No language-detector gate; harm to English is
measured on the E11 off-target panel instead. All layers rather than PAD's blocks 3–15 because
that placement was chosen on MGSM, which is a test set here.

**Loss and optimisation.** Cross-entropy for both (the write adapter has no usable teacher for KL);
one KL comparison on the read adapter. AdamW, no weight decay, peak learning rate 1e-4, 10% warm-up
then cosine to a tenth, batch 8, gradient clipping 1.0, 5 epochs (about 350 updates). Ten
checkpoints; keep the one with the lowest loss on a 128-question check set drawn from practice
outside the agent's 512, then confirm it by generating on that set (accuracy, repetition rate).
Solutions are generated once and shared by all seeds; a random correct solution is kept, not the
shortest; truncated solutions are excluded; the length cap is set from the data (Telugu is long).

**Pilot, then freeze.** Two cells (7B Bengali, 3B Telugu), read and write, learning rates 5e-5 /
1e-4 / 2e-4, practice data only. It fixes the learning rate for every cell and checks that the
lowest-loss checkpoint is also the most accurate; if not, select on accuracy everywhere. Before any
write adapter is trained, count per cell how many of the 512 have an own correct target-language
solution; a very low count goes back to the user.

**Engineering.** Position-dependent adapters cannot be scored fast as things stand. They need to be
built into the vLLM path and validated against exact HF generation. This also gives the exact
boundary the locus rerun needs.

**What is built (2026-12-19).** `src/e12/lora.py` is the adapter itself: a wrapper around each
projection that carries any number of named low-rank updates, each multiplied by a per-token mask,
plus the exact generation path (the prompt pass and the answer steps are gated separately). No
`peft`: the box has none and it has no per-position gate. `scripts/e12_lora_data.py` produces the
targets and the coverage count; `scripts/e12_lora_train.py` trains one adapter. The checks that
were run, on a tiny random Qwen2 and then end to end on the box: an untrained adapter changes
nothing; with the gates off the model is the base model; teacher-forced logits under the training
masks reproduce gated generation token for token in all three arms (read, write, both), which is
the test that training and inference see the same thing; left padding does not change a row; a
frozen read adapter receives no gradient; the panel the data step draws is the agent's panel
(`the harness draw reproduces it: True` on 3b-te).

Two traps found by running it. Gradient checkpointing re-runs each block during the backward pass,
so the masks must still be set then; clearing them after the forward pass makes the recomputed
block a different graph and torch raises. And the output layer must be applied only where it is
needed (the solution tokens in training, the last position in generation): projecting a whole
5,000-token Telugu prompt to a 150k vocabulary is what ran a shared card out of memory.

**Measured cost (3B, Telugu, on a card shared with another training job).** A training example is
about 4,800 tokens, nearly all of it the eight worked examples, and takes about 1.6 s forward and
backward with gradient checkpointing at a peak of 8 GB. The fixed recipe is 640 examples for five
epochs, so roughly an hour and a half per 3B Telugu adapter including the ten check-loss passes;
7B is perhaps two to three times that, Bengali and Swahili less because their prompts are shorter.
The earlier "10 to 15 minutes per adapter" guess was wrong by that factor, because it ignored the
length of the prompt. Batching several examples per forward pass (`--micro`) is the first thing to
try when a card is free: 8 GB leaves room.

**The fast path (built and gated 2026-12-19).** `src/e12/vllm_lora.py` applies the same gated
updates inside vLLM, so adapters can be scored at vLLM speed; `scripts/e12_lora_score.py` is the
scorer (items, seeds, sampling and scoring are `e11_score`'s, so its shards pair row by row with
the frozen-model and agent-run shards). A vLLM forward is one flat list of tokens from many
requests, and whether a token is prompt or answer needs its own request's prompt length. The
model runner writes that down each step (`prepare_inputs` returns the batch's request spans and
slots, `req_states.prompt_len` the prompt lengths), so the masks are computed per token from the
engine's own record: read is `position < P`, write is `position >= P - 5`. Hooks on the four
projection modules add the updates; vLLM fuses q/k/v and gate/up into single modules, so an
adapter on one of them is an update to a slice of the fused output. Prefix caching stays on (a
cached block's masks depend only on position and prompt, and only a prompt with the same leading
tokens reuses it); switching adapters resets the cache. It needs eager mode, not CUDA graphs.

One thing to know before touching it: this box's vLLM 0.33 runs the *newer* runner class
(`vllm.v1.worker.gpu.model_runner`). The older `gpu_model_runner.py` sits beside it in the same
package with different fields, and reading that file instead cost one wrong first cut. The
module refuses to load on a runner it does not recognise rather than guess.

The gate is `scripts/e12_validate_vllm_lora.py`, and it passes on 3B with random adapters of the
real shape (rank 16, all layers, all seven projections), on Telugu alone and on four languages
interleaved. It compares token by token, feeding HF the tokens vLLM produced, because end-to-end
agreement measures nothing under chaotic decoding (CLAUDE.md, Corrections #2). Three checks:

1. *Bookkeeping, with no rounding in it.* Every token of every forward is checked against the
   finished outputs (it must be the token at that position of that request), and every mask value
   the hooks multiplied by is checked against the rule for the request's true prompt length.
   101,208 tokens and as many mask values on the Telugu run: none wrong.
2. *The arms agree with HF.* Distance between the two engines' top-five distributions, mean over
   steps, Telugu: no adapter 0.0049, read 0.0049, write 0.0070, both 0.0041; the same runs against
   HF with the adapter switched off are 0.045 to 0.059.
3. *Single-token probes.* A strong third adapter on exactly one token, at P-6, P-5, P-1 and P.
   HF matches with the probe on the same token (0.007 to 0.017) and not with it one token to
   either side (0.022 to 0.20). This is the numerical proof that both boundaries sit on the same
   token in both engines.

Two things the gate taught. A real adapter that is wrong by one token moves the output *less*
than bf16 rounding accumulated over a 5,000-token prompt, so comparing output distributions
cannot prove a boundary; that is why checks 1 and 3 exist. And a strong random read adapter
amplifies rounding: on the interleaved run the read arm sat at 0.033 from HF against a
no-adapter 0.008, which looked like a fault until HF was compared with itself at float32 and came
out 0.031 apart (both: 0.038 HF-vs-HF, 0.042 vLLM-vs-HF; Telugu rows at the floor, Swahili
worst). The gate now measures that floor and judges against it.

It also passes with a **trained** read adapter (the first checkpoint of the 3B Telugu pilot, half
an epoch in): read arm 0.0089 from HF under the same masks against 0.174 with the adapter off,
top-token match 0.997. **Still owed:** a trained write adapter, and a passing verdict on 7B.

**7B: the gate fails on its probes as written, and nothing 7B is scored through the fast path until
that is settled (2026-12-21).** Telugu, 24 prompts, random adapters. What passes: the bookkeeping
(101,208 tokens and as many mask values, none wrong) and all three adapter arms (read 0.0069, write
0.0064, both 0.0080 from HF under the same masks, against a no-adapter 0.0046 and 0.068 to 0.088
with the adapter off). What fails is check 3. The probes at P-6 and P-5 behave as on 3B (0.010 and
0.012 on the same token, 0.029 to 0.049 one token away; one "probe off" comparison is 2.7 times
further instead of 3). The probes at P-1 and P sit at 0.043 and 0.058 on the same token, above the
0.02 bound, with the alternatives at 0.11 to 0.15: nearest in every case, but by a factor of 1.9 to
3.1, not 3.

The stored vLLM output says why, short of proof. On 3B the std-0.2 probe drives the probed
position onto one junk token (the same token at about 0.27 on all 24 prompts). On 7B the same
probe leaves that position near-uniform over the vocabulary: the top token averages 0.07, the gap
to the second 0.04, the smallest gap 0.000, and the token differs on every prompt. A distribution
that flat is decided by rounding, so HF's top token matching vLLM's on none of 24 prompts is what
rounding alone predicts, and so is a same-token distance several times the usual floor. The
wording above, that "the fixed bound and the probes do not need" a measured floor, was wrong for
7B. The ratio rule presumes the floor sits far below the off-by-one distance; here it does not.

So the gate gained two things, written before the 7B data is re-read (`e4ca987`). A paired count
that assumes no scale: per prompt, is HF with the probe on the same token nearer to vLLM than HF
with the probe one token to either side, or off; a probe passes on the 3x ratio or, failing that,
when the same token is nearer on enough prompts for a one-sided sign test at p < 0.001 (20 of 24).
And a rounding floor that fits on a shared card: a second HF pass at bf16 with eager attention,
compared with the first by `noise --other bfloat16-eager`, re-judges the 0.02 bound per probe as
it already did per arm (a float32 copy of 7B is 30 GB). The fixed-bound verdict stays FAIL in the
record and both readings are printed. Checked on the Mac with HF float32 standing in for vLLM on
1.5B: the aligned case passes at distance 0.0000 with 10 of 10 on every comparison, and a probe
stored from a run one token early is caught (the true position at 0.0001 and nearer on 10 of 10,
the claimed one at 0.28). The same stand-in against a bf16 CPU reference put correctly aligned
probes 0.06 to 0.13 apart, which is the flat-regime effect reproduced with one code path on both
sides. `logs/e11/e12_gate_recheck.sh` on the box runs the re-reading when chain A releases its 7B
engine: 3B Telugu first as a positive control on real vLLM output, the four-language 3B run with
both floors to calibrate the eager floor against float32, then 7B. If 7B still fails after that,
the next step is a float32 floor on an empty card or a weaker probe at P-1 and P, not a looser
rule.

**The recheck ran (2026-12-21 evening); 7B is one measurement short of a verdict.** The positive
control passes as before: 3B Telugu with random adapters, on the fixed bounds and on the paired
count. On 7B the paired count is unambiguous. HF with the probe on the same token is nearer to
vLLM than HF with the probe one token to either side, or off, on 22 to 24 of the 24 prompts in
every one of the twelve comparisons (p at most 2e-5), so the engine applies each mask at the token
the trainer does, and the two probes that had failed only the 3x ratio (P-6, P-5) now pass. What
still fails is the fixed 0.02 bound on the same-token distance at P-1 (0.0429) and P+0 (0.0583),
which is the thing a same-precision floor is for, and the eager reference that would give it ran
out of memory: it was started beside the 7B Bengali pilot's training job and needs more than the
25 GB that left. It needs an empty card.

The 3B four-language run, where both floors fit, calibrates the cheaper one. Mean distance, HF
bf16 against HF float32 / HF bf16 against HF bf16 with eager attention / vLLM against HF bf16:

| | base | read | write | both | P-6 | P-5 | P-1 | P+0 |
|---|---|---|---|---|---|---|---|---|
| float32 floor | 0.0068 | 0.0314 | 0.0072 | 0.0382 | 0.0071 | 0.0070 | 0.0110 | 0.0134 |
| eager floor | 0.0118 | 0.0661 | 0.0141 | 0.0721 | 0.0137 | 0.0128 | 0.0179 | 0.0255 |
| vLLM | 0.0080 | 0.0333 | 0.0077 | 0.0418 | 0.0080 | 0.0080 | 0.0111 | 0.0133 |

vLLM sits at the float32 floor on every row, which is the result the gate wants. But the eager
floor is 1.6 to 2.1 times the float32 one, so judging against 1.5 times an eager floor would be
about twice as lenient as the rule the 3B gate passed under. The allowance against an eager
reference is therefore 0.7 times the floor (`noise --factor`, the default when the reference is
eager): never looser than 1.5 times float32 on any of these rows, and 3B still passes under it.
That number was fixed before any 7B floor existed. The measurement is scheduled for the first
moment GPU 3 is empty (`logs/e11/e12_7b_block.sh`, behind the running agent run, with a queue
hold so the next job waits for it); if the gate then passes it goes straight on to score the 7B
Bengali pilot, and if not it scores nothing.

**Coverage of own solutions, 3B (2026-12-19).** Questions of the 512 with at least one correct,
complete solution by the untouched model, from 4 English and 8 native samples each:

| 3B | own English solution | own native solution | native by fallback translation only | no native target |
|---|---|---|---|---|
| Bengali | 480 | 334 | 11 | 167 |
| Telugu | 473 | 154 | 18 | 340 |
| Swahili | 477 | 118 | 31 | 363 |

Read adapters are well covered everywhere (92% or more). Write adapters are not: Telugu has a
native target for 34% of the questions and Swahili for 29%, and the fallback (the model's own
translation of its English solution, kept only if the numbers and the answer survive) adds
almost nothing, passing 23 of 408 and 40 of 451. That is the low-coverage case the plan said to
bring back before training any write adapter, and it is selection as well as size: the questions
with a native solution are the ones the model already handles in the language.

**Coverage of own solutions, 7B (first pass, 2026-12-21).** Same counts, same 4 and 8 samples:

| 7B | own English solution | own native solution | native by fallback translation only | no native target |
|---|---|---|---|---|
| Bengali | 466 | 425 | 23 | 64 |
| Telugu | 490 | 286 | 92 | 134 |
| Swahili | 472 | 237 | 125 | 150 |

7B is better covered everywhere: an own native solution for 83%, 56% and 46% of the questions,
and the fallback translation now does real work (it is the only target for 92 of the 226 Telugu
questions without a native solution and 125 of 275 in Swahili, against 18 of 358 and 31 of 394 on
3B). The
check sets follow the same pattern (108, 80 and 63 of 128 with an own native solution).

**Decision (user, 2026-12-21): take more samples per question.** The own-solutions rule stays; what
changes is how hard we look for an own native solution. `e12_lora_data.py --top-up 64` draws
native samples 8 to 63 in doubling stages (16, 32, 64), only for questions that still have none,
and stops for a question at the first stage where one survives. A sample's seed depends only on
the question and its index, so the top-up gives what a first pass at the larger k would have kept
for those questions. It applies to every model and language, train and check alike; the first
pass is kept as `solutions.k8.jsonl` and `coverage.json` records the coverage reached at each
stage. Two things to carry into the write-up. A question first solved at the fiftieth attempt is
one the model gets right about 2% of the time, so its kept solution is more likely than the
others to be right by luck; the filter (correct, complete, in the language, not looping) does not
check the reasoning. And the selection problem shrinks but does not vanish: questions the model
never solves natively in 64 tries still have no target unless the fallback translation passed.
In the first pass the unsolved Telugu questions had many near neighbours (53 questions solved
once in 8, 27 twice), which is why a large gain is expected; the staged counts will say.

First staged count, 3B Telugu, samples 8 to 15 (train and check together): 3,568 samples for the
446 questions without a native solution took 26.8 minutes and kept 71, covering 55 new questions.
That is a 2% yield per sample against 12% in the first pass over all training questions, so the expected
"large gain" was optimistic: the questions left after eight tries are much harder for the model
in the language than the near-neighbour count suggested. Stages 32 and 64 were still running when
the box dropped off the network on 2026-12-21; their counts go here.

**Coverage after the top-up (2026-12-22), all six cells.** Training questions of 512 with an own
native solution, by samples drawn, then what is left at 64: a fallback translation only, or no
native target at all. Check-set questions of 128 at 64 samples in the last column.

| | 8 | 16 | 32 | 64 | fallback only | none | check at 64 |
|---|---|---|---|---|---|---|---|
| 3B Bengali | 334 | 364 | 401 | 427 | 5 | 80 | 107 |
| 3B Telugu | 154 | 198 | 244 | 292 | 11 | 209 | 74 |
| 3B Swahili | 118 | 164 | 203 | 238 | 21 | 253 | 64 |
| 7B Bengali | 425 | 443 | 455 | 461 | 14 | 37 | 117 |
| 7B Telugu | 286 | 313 | 356 | 385 | 56 | 71 | 104 |
| 7B Swahili | 237 | 278 | 321 | 367 | 69 | 76 | 85 |

So the first-stage count undersold it. Each doubling adds about as many questions as the one
before (3B Telugu 44, 46, 48 training questions; 3B Swahili 46, 39, 35), which is what a long tail
of per-question success rates looks like: the yield per sample falls (2%, 1.4%, 0.8% on 3B
Telugu) while the samples drawn double. The two weak 3B cells roughly double their coverage, to
57% and 46% of the training questions, and every 7B cell is above 70%. The cost was 2.6 hours for
3B Telugu (20,544 samples, long answers) and 70 minutes or less for each of the others. Two
things changed in the residue as the stages went on and belong in the write-up: in Bengali the
share of rejected samples that are correct but not in the language grows with the stage (39, 75,
144 on 3B), so the hard Bengali questions are ones the model solves by leaving Bengali; and the
luck caveat above now applies to the 61 3B Telugu questions first solved between samples 32 and
63, which the model gets right in the language under 3% of the time.

**Pilot, 3B Telugu read adapter (2026-12-19).** Three learning rates, seed 0, the fixed recipe (five
epochs, 370 updates, a checkpoint every half epoch), each about 88 minutes at a peak of 8.2 GB
beside another job; all three ran to the end. Every checkpoint was then generated from on the 128
check questions with the fast scorer (eval seed 0). The untouched model scores 0.102 on those
questions, answers in Telugu and averages 1,056 tokens. Check loss, then accuracy:

| update (epoch) | lr 5e-5 | lr 1e-4 | lr 2e-4 |
|---|---|---|---|
| 37 (0.5) | 0.398 · 0.234 | 0.365 · 0.258 | 0.352 · 0.297 |
| 74 (1.0) | 0.345 · 0.258 | 0.331 · 0.281 | 0.321 · 0.336 |
| 111 (1.5) | 0.328 · 0.320 | 0.316 · 0.359 | 0.312 · 0.320 |
| 148 (2.0) | 0.319 · 0.375 | **0.308** · 0.375 | **0.303** · 0.383 |
| 185 (2.5) | 0.320 · 0.352 | 0.318 · 0.430 | 0.311 · 0.492 |
| 222 (3.0) | **0.315** · 0.414 | 0.311 · 0.430 | 0.311 · 0.516 |
| 259 (3.5) | 0.316 · 0.391 | 0.330 · 0.406 | 0.342 · **0.523** |
| 296 (4.0) | 0.322 · 0.406 | 0.334 · 0.453 | 0.339 · 0.469 |
| 333 (4.5) | 0.330 · **0.438** | 0.363 · 0.461 | 0.381 · 0.484 |
| 370 (5.0) | 0.334 · 0.391 | 0.369 · **0.477** | 0.400 · 0.469 |

The read adapter does what it was built to do: from 0.10 to between 0.40 and 0.52, with every
answer in English (in-Telugu rate 0.000 at all thirty checkpoints) and about 230 tokens long
instead of 1,056. For scale, and with the warning that these are different question sets, the best
hand-written prompt on 3B Telugu reaches 0.25 on held-out. The held-out and MGSM scores are what
count and are not run yet.

**The lowest-loss checkpoint is not the most accurate one, so checkpoints are selected on check
accuracy everywhere**, which is the rule this section set before the pilot. Check loss bottoms out
at epoch 2 to 3 and then climbs while training loss keeps falling (to 0.08 at lr 2e-4), the
ordinary sign of fitting the exact wording of 512 solutions; accuracy from generation keeps rising
through that, and at lr 2e-4 the lowest-loss checkpoint scores 0.383 against 0.523 three
checkpoints later. Teacher-forced loss on one sampled solution per question punishes a correct
solution worded differently, so it stops tracking the thing we want once the adapter is confident.
The trainer still writes `adapter.pt` at the lowest loss; with `--keep-all` the choice is made
afterwards by the scorer.

One eval seed of 128 questions has a standard error of about 0.04, which cannot separate lr 1e-4
from 2e-4 or one late checkpoint from the next, so all thirty checkpoints were scored on eval seeds
1 and 2 as well. Mean check accuracy over the three seeds (384 answers per cell; the untouched
model is 0.094):

| update (epoch) | lr 5e-5 | lr 1e-4 | lr 2e-4 |
|---|---|---|---|
| 37 (0.5) | 0.216 | 0.222 | 0.268 |
| 74 (1.0) | 0.258 | 0.307 | 0.352 |
| 111 (1.5) | 0.323 | 0.367 | 0.364 |
| 148 (2.0) | 0.370 | 0.375 | 0.412 |
| 185 (2.5) | 0.375 | **0.456** | 0.487 |
| 222 (3.0) | 0.411 | 0.417 | 0.490 |
| 259 (3.5) | 0.414 | 0.440 | **0.513** |
| 296 (4.0) | 0.448 | 0.424 | 0.485 |
| 333 (4.5) | **0.451** | **0.456** | 0.497 |
| 370 (5.0) | 0.399 | 0.451 | 0.487 |

Three seeds confirm both readings of the one-seed table. The loss-selected checkpoint scores
0.411, 0.375 and 0.412 against a best of 0.451, 0.456 and 0.513, so selecting on loss costs four
to ten points. And the rates are ordered: over the last six checkpoints lr 2e-4 averages 0.493,
1e-4 0.441 and 5e-5 0.416, with 2e-4 ahead at nine of the ten checkpoints. From epoch 2.5 on, the
two higher rates are flat within their noise, so the exact checkpoint matters much less than the
rate.

**The best rate is the top of the grid, so the grid is extended upward before it is frozen.** A
fourth 3B Telugu run at lr 4e-4 was started on 2026-12-21, and the 7B Bengali half of the pilot
runs 1e-4 / 2e-4 / 4e-4 rather than the 5e-5 / 1e-4 / 2e-4 written above, since 5e-5 was plainly
the worst here. The write half of the pilot waits on the coverage decision.

**lr 4e-4, 3B Telugu (2026-12-21): the gain has flattened, so the grid stops here.** Same recipe,
111 minutes on a card shared three ways. Check loss by checkpoint: 0.337, 0.315, 0.312, **0.300**,
0.307, 0.310, 0.334, 0.338, 0.382, 0.403, so again lowest at epoch 2 and climbing after. Mean check
accuracy over the three eval seeds: 0.328, 0.372, 0.401, 0.411, 0.466, 0.471, 0.536, 0.495, 0.505,
**0.547**; every answer in English, about 230 tokens. Over the last six checkpoints that is 0.503
against 0.493 at 2e-4, 0.441 at 1e-4 and 0.416 at 5e-5: each doubling bought 2.5, 5 and then 1
point, and one point is well inside the noise (a 384-answer mean has a standard error near 0.025,
and this is one training seed). 4e-4 is ahead of 2e-4 at seven of ten checkpoints and has the best
single checkpoint, the last one, against 0.513. An 8e-4 run is not worth a card: the curve is flat
and the loss already overfits hardest at the top rate.

The rate is frozen after the 7B Bengali half, by a rule fixed now: take the rate with the highest
last-six mean summed over the two pilot cells; if the top two are within 0.02 of each other,
take the lower one, since it is the safer choice for the cells that were not piloted (other
languages, write adapters). On 3B Telugu alone that rule gives 2e-4.

**7B gate passed (2026-12-23 04:00 UTC), so 7B adapters can be scored.** The eager reference ran
on an empty card at the second attempt. HF bf16 against HF bf16-eager, the rounding floor at this
precision: base 0.0387, read 0.0544, write 0.0456, both 0.0650, probes 0.0459 / 0.0516 / 0.1090 /
0.1194. vLLM against HF bf16: 0.0046, 0.0069, 0.0064, 0.0080 and 0.0097 / 0.0122 / 0.0429 /
0.0583. Every arm is inside 0.7 x its floor, including the two probe positions that failed the
fixed 0.02 bound (0.0429 against 0.076, 0.0583 against 0.084), and the paired count already put
the probe on the right token at all four positions. The verdict that was fixed in advance
(0.7 x the eager floor, probes on the ratio or the paired count) is PASS. The ratio rule alone
still fails at three probe positions on 7B, as it did before the floor was known: at this
model size a one-token shift of the probe moves the output by less than three times the
rounding noise, which is why the paired count was added.

**7B Bengali read pilot, scored on the check set (three eval seeds, 384 answers per cell).**

| update | lr 1e-4 | lr 2e-4 | lr 4e-4 |
|---|---|---|---|
| 36 | **0.711** | 0.656 | 0.656 |
| 73 | 0.706 | 0.640 | 0.578 |
| 109 | 0.682 | 0.680 | 0.672 |
| 146 | 0.708 | **0.688** | 0.672 |
| 182 | 0.669 | 0.659 | 0.674 |
| 219 | 0.653 | 0.669 | 0.685 |
| 256 | 0.659 | 0.675 | **0.735** |
| 292 | 0.674 | 0.669 | 0.653 |
| 328 | 0.669 | 0.669 | 0.669 |
| 365 | 0.672 | 0.667 | 0.659 |

Nothing here separates the rates: last-six means are 0.666, 0.668 and 0.679, a spread of one
point where a 384-answer mean has a standard error near 0.024, and no curve rises with training
(1e-4 is best at its first checkpoint). All answers are in English. The unadapted 7B score on
this check set was not in the scoring job, so whether the read adapter helps 7B Bengali at all is
not yet known; the frozen model's 0.733 on held-out Bengali and the translation ceiling above
(0.791, already reached by a prompt) both say there is little for it to gain. That base score is
the first thing to run when the card is ours again.

**Learning rate frozen at 4e-4, by the rule, narrowly.** Last-six means summed over the two pilot
cells: 4e-4 1.183 (0.5035 + 0.6793), 2e-4 1.161 (0.4931 + 0.6680), 1e-4 1.107. The top two differ
by 0.0217, just outside the 0.02 band that would have selected the lower rate. The rule was fixed
before the 7B numbers existed, so it stands and every cell trains at 4e-4; the margin is recorded
because it is 0.002, and because 4e-4 is also the rate whose check loss overfits hardest, which
is one more reason checkpoints are selected on check accuracy and not on loss.

## Combinations

Best prompt with the agent's edit, and best prompt with the read adapter, to test whether the
gains add (they did for the Telugu edit plus forced English: 33% -> 40% -> 49% on 7B).

## Run list (core sanctioned 2026-12-19; extras not)

See the conversation of 2026-12-19 for the estimates given to the user. In order: (A) preparation
without GPUs; (B) engine work for position-dependent adapters; (C) prompt grid and translation
ceiling; (D) LoRA solutions, coverage count, pilot, main grid, extras, scoring; (E) agent runs —
8 Swahili weight runs and 12 prompt-only runs, on the user's seat; (F) locus rerun, combinations;
(G) audits.
