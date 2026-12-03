---
license: cc-by-sa-4.0
language:
- en
pretty_name: Halet Çambel corpus and questions
size_categories:
- n<1K
task_categories:
- question-answering
configs:
- config_name: default
  data_files:
  - split: train
    path: corpus.csv
---

# Halet Çambel: context corpus and task questions (11-697 HW4)

**Team:** Peiyang Song, Weihua Du
**Assigned person:** Halet Çambel (1916–2014), Turkish archaeologist (Karatepe, Çayönü) and the first woman of
Muslim background to compete at the Olympic Games (fencing, Berlin 1936).

## Contents

| File | Rows | What it is |
| --- | --: | --- |
| `corpus.csv` | 369 | Context documents, columns `title`, `pageid`, `text` (the schema of `bbasavar/wiki-corpus-v1`) |
| `questions_dev.jsonl` | 40 | Task questions, 10 per type (factoid, complex, multi_hop, unanswerable) |
| `questions_test.jsonl` | 40 | Task questions, 10 per type |

```python
from datasets import load_dataset
corpus = load_dataset("p-song1/halet-cambel-qa", split="train")  # corpus[i] -> {"title", "pageid", "text"}
questions = load_dataset("json", data_files={split: f"hf://datasets/p-song1/halet-cambel-qa/questions_{split}.jsonl"
                                             for split in ("dev", "test")})
```

## How the corpus was collected

Every document is an English Wikipedia article (898k words in total, median 1,301 words per article), read on
1 December 2026 from its public page `https://en.wikipedia.org/wiki/<title>`. Wikipedia's robots.txt allows
these pages but disallows `/w/` and `/api/` (search, backlinks) for generic clients, so only article pages were
requested, one at a time with a pause between requests. `pageid` is Wikipedia's page id. No text was written or
edited by a language model.

The article list was built in tiers, so that the people, places, events and works linked to her are covered and
multi-hop and near-miss questions are possible (1 + 50 + 300 + 18 = 369 articles):

1. **Her article** (`Halet Çambel`).
2. **Every article it links to** (50): her family (father Hasan Cemil Çambel, grandfather Ibrahim Hakki Pasha),
   husband Nail Çakırhan, teammate Suat Aşani, mentor Helmuth Theodor Bossert, Karatepe, the Karatepe bilingual,
   the Karatepe-Aslantaş Open-Air Museum, the 1936 Summer Olympics, Istanbul University, the Prince Claus Fund,
   the women of the 2023 Goethe-Institut exhibition, and the places of her life (Berlin, Istanbul, Akyaka).
3. **Hub articles and their links** (300): 13 hub articles on the closest people, places and works (her
   husband, father, grandfather, mentor, teammate, Karatepe with its museum and inscription, Akyaka, Çayönü,
   Robert Braidwood, and the two 1936 Olympic pages she appears on); two of them, Çayönü and Turkey at the 1936
   Summer Olympics, are not linked from her article. From the hubs we took the links in their prose, and every
   link of the two Olympic pages (whose result tables list every fencer): 298 more articles. Linked pages over
   10,000 words (country and city overviews) and the other-year "Turkey at the … Olympics" pages were left out.
4. **Selected extra articles** (18): articles that mention her without being linked from her article, found by
   scanning the `wikimedia/wikipedia` 20231101.en dump for "Çambel" (Mustafa Kemal Kurdaş, Nimet Özgüç, C. H. E.
   Haspels, Zehra Say, Hittitology, TrowelBlazers, the Ottoman Military College, 1916 and 2014 in archaeology, the
   list of Robert College alumni, and Kadın Gazetesi, which names a different Çambel), and near-miss articles on
   similar people, sites and events (Tahsin Özgüç, Jale İnan, Afet İnan, Muazzez İlmiye Çığ, Carchemish, the Keban
   Dam, Middle East Technical University). Other selected titles (Hattusa, Kadirli, Aslantaş Dam, Samʾal, ...)
   were already in the corpus through tier 3.

Pages are converted to plain text in the style of the course corpus: section headings and paragraphs separated
by blank lines, list items and table rows one per line (cells joined by ` | `), the infobox kept as
`Label: value` lines under the lead, and references, navigation boxes, image captions and the "See also",
"References", "Notes" and "External links" sections removed. Disambiguation pages and pages under 25 words were
skipped, and redirects were resolved to their target page.

## How the questions were written

We followed our HW1 process. Each question draft (drafted with an LLM assistant, Claude Code, from the corpus
articles) names its evidence by article title and a verbatim quote; a script expanded every quote to its corpus
paragraph (the gold `context`), checked that every gold answer occurs verbatim in its context at `answer_start`,
that every title exists in the corpus, and that no two questions are near-duplicates (TF-IDF cosine ≥ 0.8).
Questions target specific, lesser-known facts; a closed-book Llama 3.1 8B answers none of the 60 answerable
questions.

- **factoid**: one fact from one paragraph ("In what year did Halet Çambel become emeritus?").
- **complex**: why/how questions whose answer is a clause ("How did Halet Çambel save the archaeological sites
  threatened by the plan to dam the Ceyhan River?").
- **multi_hop**: the question describes an entity without naming it, and the answer is in that entity's own
  article ("In which town in southwestern Turkey was Halet Çambel's husband born?": her article names Nail
  Çakırhan, his article gives Ula). `context_index` points at the final hop.
- **unanswerable**: facts that are not in the public record, each with a near-miss title and paragraph ("What
  brand of foil did Halet Çambel fence with at the 1936 Summer Olympics?"). These store
  `answers = {"answer_start": [-1], "text": [""], "context_index": [1]}`, like the course question bank.

The 80 questions were split 50/50 into dev and test, stratified by type, with a fixed seed; ids are numbered in
shuffled order and do not reveal the type.

## License

Text from Wikipedia, licensed under CC BY-SA 4.0; attribution to the Wikipedia contributors of each article
(`https://en.wikipedia.org/wiki/<title>`). The questions are released under the same license.
