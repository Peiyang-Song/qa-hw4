---
title: "Homework 4 Report: End-to-End QA about Halet Çambel"
author: "Peiyang Song, Weihua Du"
---

Dataset: `p-song1/halet-cambel-qa` on Hugging Face. Endpoint: <https://p-song1-halet-cambel-qa.hf.space> (`/answer`,
web UI at `/`). Generator for every run: Llama 3.1 8B Instruct (`us.meta.llama3-1-8b-instruct-v1:0`). EM and source
precision/recall are printed by `src/eval_generation.py` on the submitted run files; false abstention rates, EM on
answerable questions and gold-title coverage of `context_titles` are computed from the same files by
`src/analysis.py`.

# 1. Corpus and task

**Person.** Halet Çambel (1916–2014), the Turkish archaeologist of Karatepe and Çayönü and the first woman of
Muslim background to compete at the Olympics (foil, Berlin 1936).

**Corpus.** 369 English Wikipedia articles (898k words), read from their public `/wiki/` pages on 1 December 2026
as robots.txt allows, in the format of `bbasavar/wiki-corpus-v1`, with Wikipedia page ids. Tiers: her article; the
50 it links (family, husband Nail Çakırhan, teammate Suat Aşani, mentor Helmuth Bossert, Karatepe with its
inscription and museum, the 1936 Olympics, institutions, places); 300 from 13 hub articles (closest people and
sites, the two 1936 Olympic pages listing every fencer) and their links, skipping pages over 10,000 words; and 18
selected articles that mention her (found by scanning a Wikipedia dump) or are near misses.

**Questions.** 80, 20 per type, made with the HW1 process from drafts written with an LLM assistant (see
`AI_USE.md`): each draft quotes its evidence; a script expands quotes to corpus paragraphs, checks every answer
verbatim at `answer_start`, titles and near-duplicates, and splits the set 40/40 into dev and test, stratified by
type. They target lesser-known facts: closed-book Llama answers none of the 60 answerable ones.

- *factoid* (one fact from one paragraph): "In what year did Halet Çambel become emeritus?"
- *complex* (why/how, clause answers): "How did Halet Çambel save the archaeological sites threatened by the plan
  to dam the Ceyhan River?"
- *multi_hop* (an entity is described, not named): "In which town in southwestern Turkey was Halet Çambel's
  husband born?" (her article names Nail Çakırhan; his gives Ula)
- *unanswerable* (absent from the public record; near-miss paragraph as context): "What brand of foil did Halet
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

**Baseline (HW3, `retrieval.py`, `prompts.py`, `generate.py`).** Articles are cut into 100-word windows; encoders
see "title + text". BM25 (lowercased, no stop words) and all-MiniLM-L6-v2 each rank all chunks; RRF ($k=60$) fuses
their top 100 into a 20-chunk pool, re-ranked by ms-marco-MiniLM-L-6-v2; the top 10 reach the generator. Prompt
p1 asks for JSON with 5 short candidates copied from the numbered passages, each citing passage numbers, or
"unanswerable" in every slot ($T=0.7$, 512 tokens, up to 3 calls until 5 parse). Qwen3-4B-Instruct ranks them by
mean token log-probability; sources are the cited titles.

**Multi-hop (`multihop.py`).** Llama ($T=0$, generic few-shot examples) splits the question into at most 3 steps,
later steps referring to earlier answers as `#k`; the chain is cut at the first later step without a reference.
Each step, with `#k` replaced by the earlier answer, is retrieved (top 5) and read into a short JSON answer. The
chain is used only if some intermediate answer is neither "unanswerable" nor named in the question; then the
contexts are the steps' chunks (last step first), then the question's top 10, deduplicated, at most 12, and the
informative "step $\to$ answer" lines join p1 as notes. `context_titles` lists every chunk any generator call saw,
including the steps of a chain that goes unused.

**Abstention (`abstain.py`, `calibrate.py`).** For a non-abstaining answer: (1) *support*: Llama ($T=0$) restates
question and answer as a claim; DeBERTa-v3-base-mnli-fever-anli gives the highest entailment probability over the
top 4 and the cited chunks, the cited chunks joined and, for a chain, the steps' evidence chunks joined; (2)
*agreement*: the share of samples 2--5 of the same prompt (in `final`, the voting samples) whose top answer agrees
(normalized containment either way). The answer becomes "unanswerable" if $0.5\,s + 0.5\,a < \tau$, with $\tau$ the
midpoint of the widest interval of thresholds with the best dev EM. On both dev runs no threshold beats never
abstaining, so that interval starts at 0 and $\tau$ is half the confidence of the least confident correct dev
answer: 0.2423 (`abstain`), 0.1893 (`final`).

**Citation (`cite.py`).** A chunk supports the answer if it contains the normalized answer as whole words (or, for
answers of 3+ content words, 80% of them). The source is the highest-ranked cited supporting chunk, else the best
supporting chunk, else the first cited one. Bridge: if the answer's article title shares no content word with the
question, the highest-ranked chunk of another article that names that title is cited too.

**improve_1: e5-small-v2** replaces MiniLM ("query: "/"passage: " prefixes): MiniLM ranked second-hop evidence low
(Appendix B). **improve_2: self-consistency voting** (`selection.py`) replaces the
likelihood re-ranker: 5 samples of p1; abstain if most samples abstain ("unknown"-style answers count); drop
candidates whose words all occur in the question; candidate at rank $r$ weighs $1/r$, and an answer's score sums,
per sample, the best weight among the answers it contains, so "outbreak of World War II" collects the votes of
"World War II"; ties go to answers found in a context, then up to 25 words, then longer.

**Final** = e5 + multi-hop + voting + gate + citation, on CPU (the endpoint skips the NLI step when $0.5\,a\ge\tau$,
which cannot change the decision; 2--25 s per question).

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

Source precision and recall are means over the 30 answerable questions (an abstention cites nothing and scores 0);
the false abstention rate is the share of the 30 answerable questions answered "unanswerable".

# 4. Comparisons

**closed_book vs baseline_rag: retrieval is what answers these questions.** EM rises from 0.175 to 0.675 on test
(0.125 to 0.650 on dev). Closed-book Llama answers none of the 30 answerable test questions: it guesses ("In what
year did Halet Çambel receive her doctorate?": "1952"; RAG: "1944" from her article) or abstains (7 of 30, its
false abstention rate of 0.233). Its 0.7 on unanswerable questions is the same caution, and it still invents
details: "What gift did Ibrahim Hakki Pasha give his granddaughter Halet on her first birthday?" gets "a golden
locket", while RAG, with the near-miss passages in view, abstains.

**baseline_rag vs multihop (multi_hop EM, source recall).** Multi-hop EM rises from 0.5 to 0.8 on test (0.2 to
0.8 on dev), and the share of answerable questions whose gold articles all reach the generator from 0.900 to 0.967
(dev 0.800 to 0.967). For "In which town in southwestern Turkey was Halet Çambel's husband born?", baseline_rag's
contexts hold her chunks and two of Nail Çakırhan's, but not the one with his birthplace, and it answers "Akyaka"
(where she is buried); multihop asks "Who was Halet Çambel's
husband?" ($\to$ Nail Çakırhan), retrieves on "In which town in southwestern Turkey was Nail Çakırhan born?" and
answers "Ula". The one loss is a format change: "1910-1911" instead of "between 1910 and 1911" fails the containment
test once the hyphen is stripped. Multi-hop source recall does not move on test (0.50 to 0.50; dev 0.40 to 0.55):
with both articles in context the generator still cites only the passage with the answer, which is what the cite
capability addresses. The decomposer also splits most single-hop questions (25 of 30 on dev, 24 on test) and builds a chain for 15
and 13 of them. That raises
complex EM on test (0.4 to 0.6: "Who were the rulers of Quwe?" first, then "a concession to the indigenous
population of Que") but costs both dev unanswerable losses (1.0 to 0.8): "Who was Hasan Cemil Çambel?" yields
"Turkish politician and historian", which counts as informative, and the final prompt then invents his favourite
novel.

**baseline_rag vs abstain (unanswerable EM, EM on answerable).** Unanswerable EM rises from 0.8 to 0.9 on test and
EM on the 30 answerable questions is unchanged (0.633 on test, 0.533 on dev), so the gate never removed a correct
answer. It caught "What was the room number of Halet Çambel's office at the Institute of Prehistory in Istanbul?"
(baseline:
"Professor"; support 0.023, agreement 0). The false abstention rate rises from 0.033 to 0.167 (dev 0.000 to 0.233)
because the gate also withdraws wrong answers to answerable questions, e.g. "Ekrem Kuşçu" for "How did the
authorities first learn about the Karatepe site?" (support 0.056, agreement 0). Those cost no EM, but they count as
false abstentions and lower source precision and recall (0.833 to 0.717), since an abstention cites nothing. On dev
the gate had no unanswerable question to catch: baseline_rag already abstains on all ten.

**baseline_rag vs cite (source precision, recall).** Precision rises from 0.833 to 0.867 on test (dev 0.757 to
0.817); recall stays 0.833 (dev 0.733 to 0.783). Keeping one supporting chunk removes unsupported titles
("Konakaltı Caravanserai": `[Nail Çakırhan, Muğla]` $\to$ `[Nail Çakırhan]`), and the bridge adds the missing
first hop: for the magazine Çambel's husband published in Konya ("Kervan"), the answer chunk is Nail Çakırhan's,
and her chunk naming him is added. Two losses keep recall flat: for the founders of Robert College the question
names the answer article, so no bridge is added and her article, cited by baseline_rag, is lost; and for a wrong
answer ("Mustafa Kemal Atatürk") the supporting chunk is the wrong article.

**baseline_rag vs improve_1 (e5 encoder).** EM 0.675 to 0.750 on test, from complex questions (0.4 to 0.7); on dev
it fell from 0.650 to 0.625 (factoid 0.8 to 0.6). On dev, retrieval improved (Appendix B: answer in top 10 0.73 to
0.80, all gold articles 0.80 to 0.87); of its four dev losses, two are the likelihood re-ranker picking another
candidate from the new contexts ("Halet Çambel" for "What inspired Halet Çambel to take up fencing as a child?")
and two are generation errors ("statue base" for "a statue base with two bulls", and an answered unanswerable). On
test, "How did Nail Çakırhan go about building the open-air museum at Karatepe, his first venture into
architecture?" gets a context set in which the
generator copies "constructed by learning from the scratch and assisted by several professional architects"
instead of baseline's "the late-Hittite site of Karatepe". We kept e5 on dev evidence, before any test run: it
raised dev retrieval (Appendix B) and, inside the final system, dev EM (0.850 vs 0.825 for `final_minilm`, one
multi-hop question), though MiniLM there had slightly better dev source scores (0.883/0.850 vs 0.867/0.817).

**baseline_rag vs improve_2 (voting).** EM 0.675 to 0.800 on test (complex 0.4 to 0.8, unanswerable 0.8 to 0.9;
dev 0.650 to 0.675, complex 0.6 to 0.8). The likelihood re-ranker favours short or high-probability spans: for
"According to the 1936 Olympic women's foil results, what remains unclear about Suat Aşani's first-round pool?" it
returns "why"; voting pools nested spans and returns "why Aşani did not face Vargha". For the room-number question
four of five samples abstain, so voting abstains. Voting does not fix multi-hop questions (0.5 on test; dev 0.2 to
0.1), which mostly lack the second article in context; the dev loss is one where the samples prefer "Mehmed II" to
the gold "Mehmed V" although the evidence is in context.

**final vs ablations.** Multi-hop matters most for EM: without it EM falls from 0.875 to 0.775 (multi_hop 0.8 to
0.5; dev 0.850 to 0.725); final_no_multihop answers "Akyaka" for the husband's birthplace, final "Ula". Citation
matters most for sources: without it precision falls from 0.917 to 0.833 and recall from 0.883 to 0.833 at equal
EM; for the magazine Çambel's husband published in Konya, final_no_cite cites only `[Nail Çakırhan]` and final
adds her article as the bridge. Removing the gate changes nothing on either split (the "Hürmüz Hanim nickname" question of error 5 gets the same
wrong answer with and without it, its confidence 0.248 above $\tau$): inside the final system
every confidence is above $\tau=0.1893$ (lowest: 0.379 dev, 0.248 test), because voting already abstains when most
samples do, which is how the final system abstains on 9 of 10 unanswerable test questions. The threshold, set midway
in the widest EM-optimal dev interval, is conservative; the test error below shows its cost.

# 5. Error analysis (test, final system)

1. **Multi-hop, wrong answer (decomposition and generation).** "In what year was construction of the dam completed
   whose reservoir flooded the site where Halet Çambel found a Storm God stele in 1982?" Gold 1984; final "1974",
   citing Keban Dam. `context_titles` contains both gold articles (Domuztepe (Aslantaş), Aslantaş Dam), so
   retrieval succeeded. The decomposer's steps were the question itself, "What dam is whose reservoir flooded the
   site …?" (no `#1`) and "In what year was #2 completed?"; the dependency check cut the chain after the first step,
   so no chain was built. On the single-step path the samples voted 1974 (4.5) over 1984 (2.17), mixing up the
   Keban and Aslantaş dams that the contexts both describe. Fault: the multi-hop mechanism, then generation.
2. **Multi-hop, wrong answer (decomposition and selection).** "Between which years did Halet Çambel's maternal
   grandfather serve as Grand Vizier of the Ottoman Empire?" Gold "between 1910 and 1911"; final "1862-1918". The
   chain found Ibrahim Hakki Pasha, but its needless second step ("In which position did Ibrahim Hakki Pasha
   serve…?" → "Grand Vizier") put "Grand Vizier" into the third ("Between which years did Grand Vizier serve as Grand
   Vizier…?"), which still answered "1910-1911". The samples nonetheless copied his lifespan from the first line
   of his article, and voting kept dash variants apart: "1862-1918" (3.0) and "1862–1918" (2.0) against "1910–1911"
   (1.0). `context_titles` holds both gold articles, so retrieval and re-ranking were right; generation and
   selection were not.
3. **Complex, EM miss on a correct paraphrase (generation and metric).** "What government plan for the Karatepe
   finds did Halet Çambel resist in the 1950s?" Gold "move the artifacts from Karatepe to a museum"; final "moving the
   artifacts to a museum". `context_titles` contains Halet Çambel, so retrieval succeeded; five samples agree on the
   paraphrase, so voting cannot recover the verbatim span. The answer is right, the containment test is not met.
4. **Complex, truncated span (answer selection).** "What was the purpose of the Keban Dam salvage operation that
   began with a meeting including Halet Çambel?" Final "to rescue artifacts" (5.0 votes) beat "rescue artifacts
   from areas destined to be submerged by the dam's construction" (4.0): the leading "to" means neither span
   contains the other, so the votes were not pooled. The gold article (Mustafa Kemal Kurdaş) is in `context_titles`:
   the fault is answer selection. A rule that strips leading
   function words would fix it.
5. **Unanswerable, answered (selection and gate).** "What nickname did Helmuth Theodor Bossert's second wife
   Hürmüz Hanim use for Halet Çambel?" Final "female archaeologist". `context_titles` shows retrieval returned the near-miss Bossert chunk
   ("remarried to Turkish woman Hürmüz Hanim") and chunks calling Çambel a "Turkish female archaeologist". One
   sample abstained; the other four put "Hürmüz Hanim" or "Halet Çambel" first, which voting drops because they
   restate the question, so a candidate ranked second in one sample won with a vote of 0.5. The gate saw agreement 0
   but support 0.496, and the confidence of 0.248 cleared $\tau=0.1893$. Counting question restatements as votes to
   abstain, rather than dropping them, would have abstained here.
6. **Multi-hop, wrong and missed source (citation).** "Who was the doctoral advisor of the American archaeologist
   with whom Halet Çambel first excavated Çayönü?" The answer, James Henry Breasted, is right, but the sources are
   `[Robert John Braidwood, James Henry Breasted]` instead of `[Çayönü, Robert John Braidwood]`: both gold articles are in
   `context_titles`, so the citation step is at fault: the bridge rule looks for the full title "Robert John Braidwood", the Çayönü chunk says "Robert Braidwood", and the Breasted article,
   which uses the full name, is cited instead.
7. **Multi-hop, missed source (retrieval).** "Which Neo-Assyrian king listed the overlord of Karatepe's founder
   among his tributaries in 738 BCE?" Right answer (Tiglath-pileser III), sources `[Awarikus, Ḫiyawa]`: no chunk
   of the article Karatepe is in `context_titles`, so the bridge took Ḫiyawa, the next article that names
   Awarikus.

# 6. Limitations

With 10 questions per type, one question moves a per-type score by 0.1 and overall EM by 0.025; a 95% interval
around 0.875 on 40 questions is roughly ±0.10, so differences of one or two questions between runs (abstain vs
baseline_rag, improve_1 vs improve_2) are not evidence of a real difference, and dev and test disagree on several of
them. Generation samples at $T=0.7$ with no seed, so a re-run with a fresh cache moves single questions. The
questions were written from our own corpus, so every answer is in it, often near the question's words, and most
questions name Çambel, which makes retrieval easier than for outside questions. The unanswerable questions ask for
obviously unrecorded details and rarely tempt the generator, so they barely test abstention (dev baseline_rag
already scores 1.0), and the gate was calibrated on 40 dev questions. Exact match counts verbatim containment, which
fails correct paraphrases (error 3) and rewards long spans; source scores depend on one gold article even where
Wikipedia repeats a paragraph across articles (the exhibition paragraph appears in five). Answer matching inside the system (voting, citation support) also strips only ASCII punctuation, so
"1862-1918" and "1862–1918" count as different answers (error 2). Some questions are weaker than intended: one
multi-hop question names its bridge ("the school, known today as Robert College"), and two unanswerable ones ask
about private writings (a diary entry, a letter) that are not, as far as we know, published, but could be. Before
the test runs, the CPU endpoint was smoke-tested for latency with three questions, one of them a test question
(the British king Çambel's grandfather met); nothing was changed because of its answer, and the only change to results that
followed (NLI on the top 4 chunks instead of all 10, for speed) was recalibrated on dev. The evaluation cannot show
how the system does on questions written by others, from sources beyond Wikipedia, which the live test will.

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
compared retrieval variants on dev (answer string in the top 10 / all gold articles in the top 10; all answerable,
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
the CPU endpoint); voting (improve_2) targets (ii) and removes the GPU-bound likelihood model from the final system.
