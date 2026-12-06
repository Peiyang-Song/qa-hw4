---
title: "Homework 4 Report: End-to-End QA about Halet Çambel"
author: "Peiyang Song, Weihua Du"
---

- Dataset: `VanishD/halet-cambel-qa` on Hugging Face. 
- Endpoint: <https://halet-cambel-qa-665648115752.us-central1.run.app> (`/answer`, web UI at `/`). 
- Generator: Llama 3.1 8B Instruct (`us.meta.llama3-1-8b-instruct-v1:0`). 

**For result checking:** EM and source precision/recall are printed by `src/eval_generation.py` on the submitted run files. False abstention rates, EM on answerable questions and gold-title coverage of `context_titles` are computed from the same files by `src/analysis.py`.

# 1. Corpus and task

**Person.** Halet Çambel (1916–2014), the Turkish archaeologist of Karatepe and Çayönü and the first woman of
Muslim background to compete at the Olympics (Berlin 1936).

**Corpus.** We collected 369 English Wikipedia articles (898k words) from their public wiki pages on 1 December 2026
as robots.txt allows, in the format of `bbasavar/wiki-corpus-v1`, with Wikipedia page ids. For selection criteria: we include her article, the
50 it links (family, husband Nail Çakırhan, teammate Suat Aşani, mentor Helmuth Bossert, Karatepe with its
inscription and museum, the 1936 Olympics, institutions, places), and 300 from 13 hub articles (closest people and
sites, the two 1936 Olympic pages listing every fencer) and their links, skipping pages over 10,000 words, and 18
selected articles that mention her.

**Questions.** We designed 80 questions with 20 per type, made with the HW1 process from drafts written with an LLM assistant (details in 
`AI_USE.md`): each draft quotes its evidence, and a script expands quotes to corpus paragraphs, checks every answer
verbatim at `answer_start`, titles and near-duplicates, and splits the set 40/40 into dev and test. To check that the questions target lesser-known facts, we evaluate the closed-book Llama, and it answers none of the 60 answerable ones.

Example questions:

- *factoid* (one fact from one paragraph): "In what year did Halet Çambel become emeritus?"
- *complex* (why/how, clause answers): "How did Halet Çambel save the archaeological sites threatened by the plan
  to dam the Ceyhan River?"
- *multi_hop* (an entity is described, not named): "In which town in southwestern Turkey was Halet Çambel's
  husband born?" (her article names Nail Çakırhan, and his gives Ula)
- *unanswerable* (absent from the public record, with a near-miss paragraph as context): "What brand of foil did Halet
  Çambel fence with at the 1936 Summer Olympics?"

# 2. System design

```{=latex}
\begin{figure}[H]
\centering
\begin{tikzpicture}[
  node distance=5mm and 4mm, >={Stealth[length=2mm]},
  box/.style={draw, rounded corners=2pt, align=center, font=\footnotesize, inner sep=3pt, text width=31mm, minimum height=13mm},
  tag/.style={font=\scriptsize\bfseries, text=black!60}]
\node[box] (ret) {\textbf{Retrieve}\\BM25 + e5-small, RRF\\$\to$ 20, cross-encoder $\to$ 10};
\node[box, right=of ret] (dec) {\textbf{Decompose}\\steps with \#$k$ refs\\(Llama, $T{=}0$)};
\node[box, right=of dec] (hop) {\textbf{Per step}: fill \#$k$,\\retrieve 5, read short\\answer (Llama, $T{=}0$)};
\node[box, right=of hop] (merge) {\textbf{Contexts}: step chunks\\+ question chunks ($\le$12)\\+ chain notes};
\node[box, below=9mm of ret] (gen) {\textbf{Generate} prompt p1\\5 samples $\times$ 5 JSON\\candidates ($T{=}0.7$)};
\node[box, right=of gen] (vote) {\textbf{Vote}: majority\\abstains? else score\\nested spans};
\node[box, right=of vote] (gate) {\textbf{Gate}: $0.5\,$NLI support\\$+\,0.5\,$agreement $<\tau$\\$\Rightarrow$ unanswerable};
\node[box, right=of gate] (cite) {\textbf{Cite}: best cited\\supporting chunk\\+ bridge article};
\node[left=3mm of ret, font=\footnotesize] (q) {question};
\node[right=3mm of cite, font=\footnotesize, align=left] (out) {answer,\\sources};
\draw[->] (q) -- (ret); \draw[->] (ret) -- (dec); \draw[->] (dec) -- (hop); \draw[->] (hop) -- (merge);
\draw[->] (merge.south) -- ++(0,-3.5mm) -| ([xshift=9mm]gen.north);
\draw[->, dashed] (ret.south) -- node[left, font=\scriptsize, align=right] {single step, or no\\step finds anything new} (gen.north);
\draw[->] (gen) -- (vote); \draw[->] (vote) -- (gate); \draw[->] (gate) -- (cite); \draw[->] (cite) -- (out);
\node[tag, above=0mm of ret] {improve\_1};
\node[tag, above=0mm of dec] {multihop};
\node[tag, above=0mm of hop] {multihop};
\node[tag, below=0mm of vote] {improve\_2};
\node[tag, below=0mm of gate] {abstain};
\node[tag, below=0mm of cite] {cite};
\end{tikzpicture}
\caption{The final system. baseline\_rag is the first box with MiniLM, then one generator call (up to 3 until 5 candidates parse) ranked by Qwen likelihood.}
\end{figure}
```

**Baseline (HW3, `retrieval.py`, `prompts.py`, `generate.py`).** Articles are split into 100-word chunks, each paired with its title. BM25 and all-MiniLM-L6-v2 retrieve relevant chunks, and reciprocal rank fusion combines their results. A cross-encoder then re-ranks the combined pool and passes the top 10 chunks to the generator. Prompt p1 asks for five short answer candidates copied from the passages, with citations, or “unanswerable” if the evidence is insufficient. Qwen3-4B-Instruct selects the candidate with the highest average token log-probability.

**Multi-hop (`multihop.py`).** Llama breaks the question into up to three linked steps, with later steps using earlier answers. The system retrieves evidence and generates a short answer for each step. It uses the chain only when an intermediate answer adds information beyond the original question. The retrieved passages and useful intermediate answers are then added to the final prompt.

**Abstention (`abstain.py`, `calibrate.py`).** The system estimates confidence from two signals: how strongly the retrieved evidence supports the answer, measured by an NLI model, and how consistently repeated samples produce the same answer. It averages these scores and returns “unanswerable” when confidence falls below a threshold chosen to maximize development-set exact match. In both development runs, abstention did not improve the best score, so the selected thresholds were low: 0.2423 for `abstain` and 0.1893 for `final`.

**Citation (`cite.py`).** The system prefers a cited passage that contains the answer, falling back to another supporting passage when needed. For multi-hop questions, it may also cite a passage connecting the question to the article containing the answer.

**improve_1: e5-small-v2.** We replace MiniLM with e5-small-v2 because MiniLM often ranks evidence needed for the second reasoning step too low (Appendix B).

**improve_2: self-consistency voting (`selection.py`).** We replace likelihood-based selection with voting across five samples of p1. Higher-ranked candidates receive more weight, and longer answers can collect votes from shorter answers they contain. The system filters out candidates that simply repeat words from the question and abstains if most samples do. Ties favor answers found in the retrieved passages and answers of a reasonable length.

**Final.** The final system combines e5 retrieval, multi-hop reasoning, self-consistency voting, abstention, and citation selection. It runs on CPU and takes 2–25 seconds per question. The endpoint skips NLI scoring when agreement alone is sufficient to pass the confidence threshold.

# 3. Main results (test, n = 40, 10 per type)

| Run | EM | factoid | complex | multi_hop | unanswerable | Src P | Src R | False abst. |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `closed_book` | 0.175 | 0.000 | 0.000 | 0.000 | 0.700 | 0.000 | 0.000 | 0.233 |
| `baseline_rag` | 0.675 | 1.000 | 0.400 | 0.500 | 0.800 | 0.833 | 0.833 | 0.033 |
| `multihop` | 0.825 | 1.000 | 0.600 | 0.800 | 0.900 | 0.783 | 0.800 | 0.000 |
| `abstain` | 0.700 | 1.000 | 0.400 | 0.500 | 0.900 | 0.717 | 0.717 | 0.167 |
| `cite` | 0.675 | 1.000 | 0.400 | 0.500 | 0.800 | 0.867 | 0.833 | 0.033 |
| `improve_1` | 0.750 | 1.000 | 0.700 | 0.500 | 0.800 | 0.867 | 0.850 | 0.033 |
| `improve_2` | 0.800 | 1.000 | 0.800 | 0.500 | 0.900 | 0.833 | 0.817 | 0.067 |
| `final` | **0.875** | 1.000 | 0.800 | 0.800 | 0.900 | **0.917** | **0.883** | 0.000 |
| `final_no_multihop` | 0.775 | 1.000 | 0.700 | 0.500 | 0.900 | 0.850 | 0.833 | 0.033 |
| `final_no_abstain` | 0.875 | 1.000 | 0.800 | 0.800 | 0.900 | 0.917 | 0.883 | 0.000 |
| `final_no_cite` | 0.875 | 1.000 | 0.800 | 0.800 | 0.900 | 0.833 | 0.833 | 0.000 |

Source precision and recall are means over the 30 answerable questions (an abstention cites nothing and scores 0),
and the false abstention rate is the share of the 30 answerable questions answered "unanswerable".

# 4. Comparisons

**closed_book vs baseline_rag: retrieval is the key.** EM rises from 0.175 to 0.675 on test
(0.125 to 0.650 on dev). Closed-book Llama answers none of the 30 answerable test questions: it either guesses
(e.g., "In what year did Halet Çambel receive her doctorate?": "1952", while RAG answers "1944" from her article) or abstains (7 of 30,
a false abstention rate of 0.233). Its 0.7 on unanswerable questions comes from the same caution, not from
knowledge: for "What gift did Ibrahim Hakki Pasha give his granddaughter Halet on her first birthday?" it invents
"a golden locket", while RAG, with the near-miss passages in view, abstains.

**baseline_rag vs multihop.** Multi-hop EM rises from 0.5 to 0.8 on test, and the
share of answerable questions whose gold articles all reach the generator rises from 0.900 to 0.967. For "In which
town in southwestern Turkey was Halet Çambel's husband born?", baseline_rag retrieves her chunks and two of Nail
Çakırhan's, but not the one with his birthplace, and answers "Akyaka" (where she is buried). Multihop first asks
"Who was Halet Çambel's husband?" ($\to$ Nail Çakırhan), then retrieves on "In which town in southwestern Turkey
was Nail Çakırhan born?" and answers "Ula". Multi-hop source recall does not move (0.50 to 0.50): even with both
articles in context, the generator cites only the passage with the answer, which is the gap the cite capability
addresses. The decomposer also splits most single-hop questions. This raises complex EM on test (0.4 to 0.6) but
causes both dev unanswerable losses (1.0 to 0.8): "Who was Hasan Cemil Çambel?" yields an informative
intermediate answer, and the final prompt then invents his favourite novel.

**baseline_rag vs abstain.** Unanswerable EM rises from 0.8 to 0.9 on test,
while EM on the 30 answerable questions is unchanged (0.633), so the gate never removed a correct answer. It caught
"What was the room number of Halet Çambel's office at the Institute of Prehistory in Istanbul?", where baseline_rag
answered "Professor" (support 0.023, agreement 0). The false abstention rate still rises from 0.033 to 0.167,
because the gate also refuses to submit wrong answers to answerable questions, e.g. "Ekrem Kuşçu" for "How did the
authorities first learn about the Karatepe site?" (support 0.056, agreement 0). These cost no EM, but they count as
false abstentions and lower source precision and recall (0.833 to 0.717), since an abstention cites nothing. On dev
the gate had nothing to catch: baseline_rag already abstains on all ten unanswerable questions.

**baseline_rag vs cite (source precision, recall).** Precision rises from 0.833 to 0.867 on test, and recall stays
at 0.833. Keeping one supporting chunk removes unsupported titles ("Konakaltı Caravanserai": `[Nail Çakırhan,
Muğla]` $\to$ `[Nail Çakırhan]`), and the bridge adds the missing first hop: for the magazine Çambel's husband
published in Konya ("Kervan"), the answer chunk is Nail Çakırhan's, and her chunk naming him is added. Recall stays
flat because two questions lose a source: one names the answer article in the question, so no bridge is added and
her article, which baseline_rag cited, is dropped, and the other has a wrong answer, so its supporting chunk comes from
the wrong article.

**baseline_rag vs improve_1 (e5 encoder).** EM rises from 0.675 to 0.750 on test, mostly on complex questions (0.4
to 0.7). For "How did Nail Çakırhan go about building the open-air museum at Karatepe, his first venture into
architecture?", the new contexts let the generator copy "constructed by learning from the scratch and assisted by
several professional architects" instead of baseline's "the late-Hittite site of Karatepe". On dev, EM fell from
0.650 to 0.625 (factoid 0.8 to 0.6) even though retrieval improved (Appendix B: answer in top 10 from 0.73 to 0.80,
all gold articles from 0.80 to 0.87): the losses come from later stages, e.g. the likelihood re-ranker picks
"Halet Çambel" from the new contexts for "What inspired Halet Çambel to take up fencing as a child?". Therefore, we kept e5 on dev evidence, before any test run: it raised dev
retrieval and, inside the final system, dev EM (0.850 vs 0.825 for `final_minilm`).

**baseline_rag vs improve_2 (voting).** EM rises from 0.675 to 0.800 on test (complex 0.4 to 0.8, unanswerable 0.8
to 0.9). The likelihood re-ranker favours short, high-probability spans: for "According to the 1936 Olympic women's
foil results, what remains unclear about Suat Aşani's first-round pool?" it returns "why", while voting pools nested
spans and returns "why Aşani did not face Vargha". For the room-number question, four of five samples abstain, so
voting abstains too. Voting does not help multi-hop questions (0.5 on test), which mostly lack the second article in
context.

**final vs ablations.** final combines e5 retrieval (improve_1), multi-hop decomposition, self-consistency voting
(improve_2), the abstention gate and citation selection. Each final_no_* run removes one of the three capabilities
and keeps everything else. Multi-hop matters most for EM (0.875 to 0.775, multi_hop 0.8 to 0.5): without it, the
husband's birthplace is "Akyaka" again instead of "Ula". Citation matters most for sources (precision 0.917 to
0.833, recall 0.883 to 0.833, same EM): without it, the Konya magazine question cites only `[Nail Çakırhan]` and
loses her article as the bridge. The gate changes nothing on either split: voting already abstains when most samples
do (9 of 10 unanswerable test questions), so every remaining confidence is above $\tau=0.1893$ (lowest 0.379 on dev,
0.248 on test). The threshold is therefore conservative, and its cost is error 3, whose wrong "Hürmüz Hanim nickname"
answer (confidence 0.248) passes the gate.

# 5. Error analysis (test, final system)

1. **Complex, EM miss on a correct paraphrase (generation and metric).** "What government plan for the Karatepe
   finds did Halet Çambel resist in the 1950s?" Gold "move the artifacts from Karatepe to a museum", final "moving the
   artifacts to a museum". `context_titles` contains Halet Çambel, so retrieval succeeded, and five samples agree on the
   paraphrase, so voting cannot recover the verbatim span. The answer is right, the containment test is not met.
2. **Complex, truncated span (answer selection).** "What was the purpose of the Keban Dam salvage operation that
   began with a meeting including Halet Çambel?" Final "to rescue artifacts" (5.0 votes) beat "rescue artifacts
   from areas destined to be submerged by the dam's construction" (4.0): the leading "to" means neither span
   contains the other, so the votes were not pooled. The gold article (Mustafa Kemal Kurdaş) is in `context_titles`:
   the fault is answer selection. A rule that strips leading
   function words would fix it.
3. **Unanswerable, answered (selection and gate).** "What nickname did Helmuth Theodor Bossert's second wife
   Hürmüz Hanim use for Halet Çambel?" Final "female archaeologist". `context_titles` shows retrieval returned the near-miss Bossert chunk
   ("remarried to Turkish woman Hürmüz Hanim") and chunks calling Çambel a "Turkish female archaeologist". One
   sample abstained, and the other four put "Hürmüz Hanim" or "Halet Çambel" first, which voting drops because they
   restate the question, so a candidate ranked second in one sample won with a vote of 0.5. The gate saw agreement 0
   but support 0.496, and the confidence of 0.248 cleared $\tau=0.1893$. Counting question restatements as votes to
   abstain, rather than dropping them, would have abstained here.
4. **Multi-hop, wrong and missed source (citation).** "Who was the doctoral advisor of the American archaeologist
   with whom Halet Çambel first excavated Çayönü?" The answer, James Henry Breasted, is right, but the sources are
   `[Robert John Braidwood, James Henry Breasted]` instead of `[Çayönü, Robert John Braidwood]`: both gold articles are in
   `context_titles`, so the citation step is at fault: the bridge rule looks for the full title "Robert John Braidwood", the Çayönü chunk says "Robert Braidwood", and the Breasted article,
   which uses the full name, is cited instead.
5. **Multi-hop, missed source (retrieval).** "Which Neo-Assyrian king listed the overlord of Karatepe's founder
   among his tributaries in 738 BCE?" Right answer (Tiglath-pileser III), sources `[Awarikus, Ḫiyawa]`: no chunk
   of the article Karatepe is in `context_titles`, so the bridge took Ḫiyawa, the next article that names
   Awarikus.

# 6. Limitations

**Test size.** With 10 questions per type, one question moves a per-type score by 0.1 and overall EM by 0.025. A
95% interval around 0.875 on 40 questions is roughly ±0.10, so differences of one or two questions between runs,
such as abstain vs baseline_rag or improve_1 vs improve_2, are not evidence of a real difference. Dev and test also
disagree on several of these comparisons. Because generation samples at $T=0.7$ without a seed, a re-run with a
fresh cache can change single questions.

**How the questions were written.** We wrote the questions from our own corpus, so every answer is in it, often
close to the question's wording, and most questions name Çambel. This makes retrieval easier than it would be for
questions written by others. The unanswerable questions ask for obviously unrecorded details, so they barely test
abstention: baseline_rag already scores 1.0 on them on dev. Exact match also requires verbatim containment, so it
fails correct paraphrases (error 1). Our evaluation therefore cannot show how the system handles outside questions,
which the live test will measure.

**Test-set exposure.** Before the test runs, we smoke-tested the CPU endpoint's latency with three questions, one
of them from test. Nothing was changed because of its answer, and the one later change (NLI on the top 4 chunks
instead of all 10, for speed) was recalibrated on dev.

```{=latex}
\clearpage
```

# Appendix A. Results on dev (n = 40)

| Run | EM | factoid | complex | multi_hop | unanswerable | Src P | Src R | False abst. |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `closed_book` | 0.125 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 0.067 |
| `baseline_rag` | 0.650 | 0.800 | 0.600 | 0.200 | 1.000 | 0.757 | 0.733 | 0.000 |
| `multihop` | 0.775 | 0.800 | 0.700 | 0.800 | 0.800 | 0.817 | 0.750 | 0.000 |
| `abstain` | 0.650 | 0.800 | 0.600 | 0.200 | 1.000 | 0.623 | 0.633 | 0.233 |
| `cite` | 0.650 | 0.800 | 0.600 | 0.200 | 1.000 | 0.817 | 0.783 | 0.000 |
| `improve_1` | 0.625 | 0.600 | 0.600 | 0.400 | 0.900 | 0.723 | 0.767 | 0.000 |
| `improve_2` | 0.675 | 0.800 | 0.800 | 0.100 | 1.000 | 0.757 | 0.717 | 0.033 |
| `final` | 0.850 | 0.800 | 0.900 | 0.800 | 0.900 | 0.867 | 0.817 | 0.000 |
| `final_no_multihop` | 0.725 | 0.800 | 0.800 | 0.300 | 1.000 | 0.833 | 0.783 | 0.067 |
| `final_no_abstain` | 0.850 | 0.800 | 0.900 | 0.800 | 0.900 | 0.867 | 0.817 | 0.000 |
| `final_no_cite` | 0.850 | 0.800 | 0.900 | 0.800 | 0.900 | 0.823 | 0.817 | 0.000 |

`final_minilm` (dev only: the final system with MiniLM): EM 0.825, precision 0.883, recall 0.850.

# Appendix B. How the Step 5 changes were chosen (dev only)

baseline_rag's dev errors were of two kinds. (i) Multi-hop evidence missing from the contexts (gold articles all
present for 0.80 of answerable questions, 0.40 of multi-hop ones), e.g. for the step "Who was Halet Çambel's American co-director at Çayönü?" the Çayönü chunk naming Braidwood
ranked 13th by BM25 but 304th by MiniLM. (ii) Selection: the right span was among the candidates but the likelihood
re-ranker preferred a shorter or wrong one ("World War II" over "outbreak of World War II"). `src/retrieval_eval.py`
compared retrieval variants on dev (answer string in the top 10 / all gold articles in the top 10, for all answerable,
then factoid, complex, multi_hop):

| Variant | all | factoid | complex | multi_hop |
|:------------------------------------------|:------:|:------:|:------:|:------:|
| baseline (100-word windows, MiniLM) | 0.73 / 0.80 | 1.00 / 1.00 | 1.00 / 1.00 | 0.20 / 0.40 |
| section-aware chunks (max 160 words) | 0.70 / 0.80 | 1.00 / 1.00 | 1.00 / 1.00 | 0.10 / 0.40 |
| bge-small-en-v1.5 | 0.80 / 0.83 | 0.90 / 1.00 | 1.00 / 1.00 | 0.50 / 0.50 |
| bge-base-en-v1.5 | 0.80 / 0.87 | 0.90 / 1.00 | 1.00 / 1.00 | 0.50 / 0.60 |
| **e5-small-v2 (improve_1)** | 0.80 / 0.87 | 1.00 / 1.00 | 1.00 / 1.00 | 0.40 / 0.60 |
| multi-qa-MiniLM-L6-cos-v1 | 0.73 / 0.80 | 0.90 / 1.00 | 1.00 / 1.00 | 0.30 / 0.40 |

e5-small-v2 improved multi-hop retrieval without losing single-hop questions, at MiniLM's size (which matters on
the CPU endpoint), and voting (improve_2) targets (ii) and removes the GPU-bound likelihood model from the final system.
