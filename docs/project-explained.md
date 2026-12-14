# Reason-Graph, Explained Simply

What the base paper did, what we did, how the results compare, and what comes next — written
for someone with no background in AI. Last updated 2026-12-09.

Diagrams use Mermaid; they render on GitHub. Numbers come from the repo's frozen results
(`results/frozen/`) and the base paper's Table 3.

---

## Contents

1. [The problem in one picture](#1-the-problem-in-one-picture)
2. [Words you need (plain meanings)](#2-words-you-need-plain-meanings)
3. [What the base paper did (BTProp)](#3-what-the-base-paper-did-btprop)
4. [What we did that matches the base paper, and how the numbers compare](#4-what-we-did-that-matches-the-base-paper)
5. [What we added on top](#5-what-we-added-on-top)
6. [Expected vs actual results](#6-expected-vs-actual-results)
7. [The final test on new data](#7-the-final-test-on-new-data)
8. [Is this enough for a paper?](#8-is-this-enough-for-a-paper)
9. [What happens next](#9-what-happens-next)

---

## 1. The problem in one picture

You ask a chatbot a question. It answers in several sentences. Most are right, but some are
wrong, and it sounds equally sure about all of them. A wrong sentence stated confidently is
called a **hallucination**.

A **hallucination detector** reads the answer and gives each sentence a score: how likely it is
to be true. Low scores flag sentences a person should double-check.

```text
Question: Could diving into water save you from a hail of bullets like in movies?

Chatbot answer, sentence by sentence           Detector's score (chance it is true)
-----------------------------------------      ------------------------------------
1. Diving into water would not save you ...    0.84
2. Bullets can travel through water and        0.26   <- flagged: probably wrong
   still cause harm.
3. Diving into water can make it harder ...    0.73
```

This example is real (FELM-Science, Llama-3-8B, our pilot run). Human experts marked sentence 2
as false: bullets slow down very quickly in water. The detector got it right.

---

## 2. Words you need (plain meanings)

| Word | Plain meaning |
|---|---|
| **LLM** | A large language model, the engine inside a chatbot (e.g. ChatGPT, Llama, Qwen) |
| **Verifier** | The LLM we use to *check* sentences. Here: Llama-3-8B and Qwen2.5-7B, small open models we can run ourselves |
| **Confidence** | How sure the verifier is that a sentence is true, read straight from the model (a number from 0 to 1) |
| **NLI model** | A separate small model that reads two sentences and says whether one *follows from*, *contradicts*, or *is unrelated to* the other |
| **Dataset** | A collection of chatbot answers where humans have already marked each sentence true or false, so we can check the detector |
| **AUROC** | Pick one true and one false sentence at random. AUROC is how often the detector gives the false one the lower score. 0.5 = coin flip, 1.0 = perfect |
| **AP (also called AUC-PR)** | Sort all sentences from most to least suspicious and check from the top. AP measures how quickly you find the false ones. A random detector's AP equals the share of false sentences, so AP must always be read next to that share |
| **F1** | One number that balances "flagged sentences that really were false" against "false sentences that were flagged" |
| **95% interval** | We re-run each comparison on 2,000 reshuffled versions of the data. The interval is where 95% of those results land. If it includes 0, the difference could be luck |
| **Development data vs held-out data** | Like a practice exam and a final exam. We tuned and explored on the practice exam (FELM-Science). The final claims come only from data we had never looked at |

---

## 3. What the base paper did (BTProp)

**Paper:** Hou et al., *A Probabilistic Framework for LLM Hallucination Detection via Belief
Tree Propagation* (arXiv 2406.06950). The method is called **BTProp**.

### The idea in one sentence

Don't just ask the model "is this sentence true?". Also ask about related statements (its
parts, its reasons, a corrected version), and combine all the answers using probability rules.
If the model doubts the parts, it should doubt the whole.

### How it works

```mermaid
flowchart LR
    A["Chatbot sentence"] --> B["Ask the verifier:<br/>how sure are you it is true?"]
    A --> C["Make related statements<br/>(children)"]
    C --> D["Ask the verifier about<br/>each child"]
    C --> E["NLI model: how does each child<br/>relate to the sentence?"]
    B --> F["Combine with probability rules<br/>(hidden Markov tree)"]
    D --> F
    E --> F
    F --> G["Final score:<br/>chance the sentence is true"]
```

The related statements form a **belief tree**. BTProp makes children in three ways (in our
example the model used only decomposition; the other two rows are illustrations):

| Way | What it does | Example for "Bullets can travel through water and still cause harm." |
|---|---|---|
| **Decomposition** | Split into smaller claims | "Bullets can travel through water." / "Bullets can still cause harm when traveling through water." |
| **Supportive premises** | Ask for reasons that would make it true | *(illustration)* "Water slows bullets but does not stop them immediately." |
| **Correction** | Ask the model to fix the sentence if it is wrong | *(illustration)* "Bullets lose most of their energy within a metre of water." |

### The worked example (real data)

```mermaid
flowchart TD
    R["Bullets can travel through water and still cause harm.<br/>model's confidence: 0.775"]
    C1["Bullets can travel through water.<br/>model's confidence: 0.006"]
    C2["Bullets can still cause harm when<br/>traveling through water.<br/>model's confidence: 0.895"]
    R -->|"part of it"| C1
    R -->|"says the same"| C2
```

- Asked about the whole sentence, the model was fairly sure it is true (0.775).
- Asked about one of its parts, it was almost sure that part is false (0.006).
- Combining them, BTProp lowers the sentence's score from 0.46 to **0.26** (after calibration,
  the step that turns raw confidence into an honest probability). The sentence is indeed false.

### What the paper tested and found

| Item | Base paper |
|---|---|
| Datasets | WikiBio-GPT3, FELM-Science, FactCheckGPT (= Factcheck-Bench) |
| Verifier models | GPT-3.5-turbo, Llama-3-8B-Instruct |
| Tree depth | 2 levels (children, and children of children) |
| Compared against | Plain confidence, chain-of-thought, SelfCheckGPT (prompt version, 20 samples), semantic uncertainty, Maieutic prompting, Focus |
| Main result | Best AUROC and AP on FELM-Science and FactCheckGPT, about 3–9% better than the best other method on average |
| Honest exceptions | On WikiBio, SelfCheckGPT wins. On FELM-Science with Llama, BTProp's AUROC (77.8) only ties SelfCheckGPT |
| Their own stated limit | Slow: the number of model calls grows quickly with tree depth |

---

## 4. What we did that matches the base paper

We rebuilt BTProp ourselves, using the authors' published prompts and tree rules, the same
Llama-3-8B model, and the same way of reading confidence. We then ran it on two of their three
datasets.

```mermaid
flowchart LR
    subgraph SAME["Same as the paper"]
      P1["BTProp method,<br/>official prompts"]
      P2["Llama-3-8B-Instruct"]
      P3["FELM-Science"]
      P4["Factcheck-Bench"]
    end
    subgraph DIFF["Different from the paper"]
      D1["Sentence rewriting:<br/>theirs GPT-3.5 + hand filtering,<br/>ours Llama + automatic check"]
      D2["Calibration:<br/>theirs from another dataset,<br/>ours from FELM-Science"]
      D3["We score a test half;<br/>they score the whole set"]
    end
```

### Comparison 1 — FELM-Science, Llama-3-8B (same method, same dataset)

F1 here is computed the paper's way so the columns are comparable.

| Method | Source | AUROC | AP | F1 |
|---|---|---|---|---|
| Plain confidence | Paper | 76.1 | 38.2 | 44.0 |
| Plain confidence | **Ours** | 74.5 | 32.9 | 44.1 |
| BTProp, depth 2 | Paper | 77.8 | 48.2 | 51.3 |
| BTProp, depth 2 | **Ours** | 72.5 | 38.4 | 44.7 |
| BTProp, depth 1 | Ours (the paper has no depth-1 result) | 74.1 | 40.3 | 47.0 |

How much BTProp improves on plain confidence:

```text
                    AUROC    AP
Paper (depth 2)     +1.7    +10.0   ##########
Ours  (depth 2)     -2.0     +5.5   #####
Ours  (depth 1)     -0.4     +7.4   #######
```

**Justification.**
- **Plain confidence nearly matches** (F1 44.1 vs 44.0, AUROC within 2 points). Our setup is
  close to theirs before any tree is built.
- **BTProp helps in the same way but less:** in both studies the gain shows up in AP, not
  AUROC. Ours is about half the size.
- **Most likely reasons for the gap:** their hand-filtered sentences (not public), their
  calibration, and our smaller test set (304 sentences, 49 false; differences under about 5
  points can be luck at this size).
- **Depth 2 did not help us** (AP 40.3 at depth 1 → 38.4 at depth 2). The paper never tried
  depth 1, so this is new information, not a contradiction.

### Comparison 2 — Factcheck-Bench, Llama-3-8B

| Method | Source | AUROC | AP | F1 |
|---|---|---|---|---|
| Plain confidence | Paper | 71.9 | 47.6 | 50.8 |
| Plain confidence | **Ours** | 68.0 | 64.2 | 67.1 |
| BTProp, depth 2 | Paper | 73.9 | 49.1 | 55.3 |
| BTProp, depth 1 | Ours (shallower — not the same setting) | 69.6 | 65.9 | 66.9 |

**Justification.** Only the **AUROC** column is comparable here, and even that only roughly.
The paper's code checks this dataset's individual **claims** (short facts the annotators cut
each sentence into); we check whole **sentences**. In our version 46% of the sentences are
false, and AP and F1 rise automatically when there are more false items to find. Our higher AP
does **not** mean we did better. On AUROC we are about 4 points below the paper, for the same
likely reasons as above plus the different unit.

### What we cannot compare, and why

| Our result | Why it is not comparable |
|---|---|
| SelfCheckGPT | They used the *prompt* version with 20 samples; we used the *NLI* version with 10 |
| BTProp on Factcheck-Bench | Ours is depth 1, theirs depth 2 |
| FELM world knowledge, Qwen model | The paper did not use them |
| The graph and all controls | Our own additions |

---

## 5. What we added on top

### Addition 1 — the answer graph (our main idea)

BTProp checks each sentence **alone**. But sentences in one answer often support or contradict
each other. Our idea: link the sentences with the NLI model and let evidence flow between them.

**Real example** (FELM-Science, a chemistry answer, both sentences are false):

```mermaid
flowchart LR
    S0["Sentence A<br/>'The number of lines in an EPR spectrum equals<br/>the number of unpaired electrons.'<br/>score alone: 0.16"]
    S1["Sentence B<br/>'Dimethylnitroxide has one unpaired electron,<br/>which will give rise to one EPR line.'<br/>score alone: 0.37"]
    S0 ---|"NLI: linked (one follows from the other)"| S1
```

Sentence B depends on rule A, and the model doubts A. In the graph, that doubt flows into B:
B's score drops from **0.37 to 0.07**. Here the graph helped.

### Addition 2 — the surrogate scorer (cheaper scores)

A small, fast model guesses the verifier's confidence for child statements, to save model calls.

### Addition 3 — the checks a careful reviewer would demand

| Check | Plain question it answers |
|---|---|
| **Shuffled links** | If we randomly re-draw the lines between sentences, does the graph still do as well? If yes, the specific links may not be doing the work. (We later found this check was too weak; see section 7) |
| **Answer pooling** | Does a simple rule ("lower a sentence's score if the rest of the answer looks shaky") do as well, with no graph at all? |
| **Reversed links** | Does the graph only work because of which sentence we call "first"? |
| **Fitted link strengths** | If we learn how strongly each kind of link should count, what does the data say? |
| **Exact vs approximate maths** | Is the shortcut used to compute graph scores accurate? |
| **Duplicated sentences** | If an answer repeats a claim, does the graph count it twice? |

```text
Shuffled links, illustrated

Real links (from NLI)             Shuffled links (random)
   A ---> B                          A      B
          |                          |       \
          v                          v        \
          C      D                   D         C

If both give the same accuracy, NLI's choice of A->B->C was probably not what helped.
Catch: with only ONE link in the answer, our shuffle had nowhere to move it.
```

### Addition 4 — more models and data

- A second verifier model, **Qwen2.5-7B**, to see whether results depend on Llama.
- Two **held-out** datasets never looked at during development: **FELM world knowledge**
  (177 answers, 487 sentences) and **Factcheck-Bench** (90 answers, 269 sentences).
- A **locked protocol** (`docs/protocol.md`): the exact tests and rules for reading them, fixed
  and saved in git *before* any held-out data was scored, so we could not adjust after seeing
  results.

---

## 6. Expected vs actual results

```mermaid
timeline
    title How the project unfolded
    Phases 0-8 : Rebuilt BTProp : Built the graph and surrogate : First draft paper
    Phase 9 : Froze the pilot : Found errors in the draft's statistics
    Phases 10-14 : Controls on development data : Shuffled links scored the same (a weak check, we later learned)
    Phase 15 : Locked the protocol : Ran 13 GPU jobs on new data, two models
    Phase 18 : Scored the new data : Main results in
```

| # | What we planned | What we expected | What actually happened | Status |
|---|---|---|---|---|
| 1 | Rebuild BTProp on FELM-Science | Numbers close to the paper | Same pattern, gain about half the size, 2–5 points lower | Done |
| 2 | Depth 2 vs depth 1 | Depth 2 better (the paper's choice) | Depth 2 slightly **worse** (AP 0.403 → 0.384) | Done |
| 3 | Graph vs trees, development data | Graph better | +0.072 AP, but within luck | Done |
| 4 | Do the NLI links cause the gain? | Yes | **Unclear:** shuffled links scored the same (0.476 vs 0.475), but the shuffle rarely changed anything | Done |
| 5 | Better link factors, fitted from data | Improvement | **No:** the gain vanished; contradiction links got weight 0 | Done, failed its check |
| 6 | Semantic entropy as extra evidence | Adds information | **No:** at chance (AUROC 0.48) | Done, failed its check |
| 7 | Surrogate scorer | Save many calls without losing accuracy | No accuracy loss when guessing child scores (63% of confidence calls), but mainly because child scores add little | Partly; live test dropped |
| 8 | Adaptive compute, claim-level links | — | Dropped once the graph idea failed (decision D57) | Dropped |
| 9 | Second model (Qwen) | Same pattern as Llama | **Same pattern:** graph above trees, shuffled links equal | Done |
| 10 | Final test on new data (section 7) | Graph gain replicates? | **It does not** | Done |
| 11 | Human audit of rewrites and links | — | Not started: needs two annotators | Waiting |

**Why things turned out this way.** The development set is small (49 false sentences). A gain
of +0.07 on such a small set can appear by luck, and on the new data it disappears. This is exactly the
situation a pre-registered held-out test is designed to catch.

---

## 7. The final test on new data

Four questions were fixed in advance. Each answer below combines both new datasets and both
models (267 answers, 756 sentences; no answer had to be removed).

| Question | Difference in AP | 95% interval | Verdict |
|---|---|---|---|
| C1. Does the graph beat plain BTProp trees? | +0.004 | −0.007 to +0.013 | **No.** The pilot's +0.072 did not come back; any real gain is at most about 0.01 |
| C2. Do the real NLI links beat shuffled links? | −0.003 | −0.008 to +0.001 | **Cannot tell.** The shuffle could change only 8 of the 68 answers that have links |
| C3. Does the graph beat simple answer pooling? | +0.060 | +0.028 to +0.089 | **Yes**, but only because the pooling rule did badly on this data (sometimes worse than plain confidence). It does not show the graph adds value |
| C4. Does BTProp beat SelfCheckGPT? | −0.006 | −0.063 to +0.050 | **No difference** overall. SelfCheckGPT wins on FELM world knowledge, BTProp on Factcheck-Bench |

### All methods, all four combinations (AP; random guessing = the false-sentence share)

```text
FELM world knowledge, Llama   (random = 0.29)
  Plain confidence  0.332  ################
  Trees (BTProp)    0.354  #################
  Graph             0.349  #################
  Shuffled links    0.349  #################
  Answer pooling    0.275  #############
  SelfCheckGPT      0.424  #####################

FELM world knowledge, Qwen    (random = 0.29)
  Plain confidence  0.429  #####################
  Trees (BTProp)    0.426  #####################
  Graph             0.410  ####################
  Shuffled links    0.421  #####################
  Answer pooling    0.356  #################
  SelfCheckGPT      0.486  ########################

Factcheck-Bench, Llama        (random = 0.46)
  Plain confidence  0.642  ################################
  Trees (BTProp)    0.659  ################################
  Graph             0.676  #################################
  Shuffled links    0.676  #################################
  Answer pooling    0.607  ##############################
  SelfCheckGPT      0.577  ############################

Factcheck-Bench, Qwen         (random = 0.46)
  Plain confidence  0.638  ###############################
  Trees (BTProp)    0.613  ##############################
  Graph             0.632  ###############################
  Shuffled links    0.631  ###############################
  Answer pooling    0.586  #############################
  SelfCheckGPT      0.588  #############################
```

**In plain words:**
- The graph and its shuffled version are always within about 0.01 of each other. That sounds like
  "the links do not matter", but the check was too weak to say so (see the box below).
- BTProp's trees beat plain confidence in two of the four combinations and lose in the other
  two. Its own advantage is small on new data.
- FELM world knowledge is hard for every method (AUROC 0.56–0.68).
- Qwen builds fewer child statements than Llama (no children for 33–42% of sentences), so the
  tree has less to work with.

> **A weak check we found while writing the paper (2026-12-14).** Our shuffle kept the number of
> links of every sentence. Most linked answers have just one link. Example: in a four-sentence
> answer with one link 3→1, sentences 2 and 4 must keep zero links, so the shuffle can only return
> 3→1 again. It is like shuffling a deck with one card.
>
> We added a second check that may put the link on *any* pair of sentences. It can change 56 of the
> 68 linked answers. Result: real links minus random links = +0.003 (−0.006 to +0.010). So real
> links are **not shown** to be better than random ones, and **not shown** to be useless either.
> The main answer, C1, does not change: the graph gives no reliable gain. Details: `05-results.md` §6.

### The same results as paper figures

**The four questions.** Each black dot is the combined answer with its 95% range; the coloured
marks are the four model-and-dataset combinations. A range that crosses the dashed zero line
means "no detectable difference".

![The four pre-registered comparisons](figures/paper/confirmatory_forest.png)

**Real links vs shuffled links.** Each grey dot is the graph with its links shuffled at random
(50 different shuffles); the orange diamond is the graph with the real links. Positions are
relative to the trees (blue line at 0). The diamond always sits
inside the grey cloud, mostly because the shuffle usually returns the same graph.

![Real links compared with 50 shuffles](figures/paper/shuffled_vs_real.png)

**Practice data vs new data.** On the practice data (grey, top) the graph looked better than
the trees, though with wide ranges. On the new data (coloured) the effect is close to zero.

![Development gain vs held-out results](figures/paper/dev_vs_heldout.png)

All methods as bar charts: [figures/paper/method_ap_by_cell.png](figures/paper/method_ap_by_cell.png).

---

## 8. Is this enough for a paper?

**Enough for the paper we chose (an analysis paper):**

- The central question — *does linking sentences help, and is it the links?* — is answered on
  data we never looked at, with tests fixed in advance, two models and two datasets.
- The main answer is narrow, not vague: the graph's average benefit is at most about 0.01 AP.
  Whether the links themselves matter stays open.
- A practice-exam gain (+0.07) that vanished on the final exam is itself a useful lesson for
  this research area.
- Every step is recorded: 13 GPU runs with no failures, two documented data incidents decided on
  file checks alone, before any result existed.

**Not enough yet — still to do before submission:**

| Gap | Why it matters | How we close it |
|---|---|---|
| Secondary analyses promised in the protocol | Reviewers will expect per-dataset and robustness results | **Done** — see the box below |
| Human audit of rewrites and links | One in four rewrites was rejected by the automatic check on FELM world knowledge | Two annotators |
| Our BTProp numbers are lower than the paper's | Reviewers will ask if our version is weaker | The authors sent us their labelled file (December 2026). **Done:** on their trees our code gives their result (78.8 / 51.3 against 79.1 / 52.3), so our scoring is right. Our Llama trees still gain less than theirs; a run on their sentences would show why |
| Different SelfCheckGPT version | Weakens comparison with the paper's baseline | State it clearly; optionally run the prompt version |
| The answer-pooling control was weak | C3 cannot be read as "graph adds value" | Report honestly; optionally add a simpler pooling rule, labelled exploratory |

**Not enough for:** claiming we beat BTProp, or claiming we reproduced its exact numbers. The
paper will claim neither.

> **The follow-up checks (done 2026-12-09), in plain words.** Each one tries to rescue the
> graph idea from a different angle, and none does:
>
> - *Tune the score conversion on each new dataset instead of reusing the old one* → same
>   answer (graph vs trees +0.008, real vs shuffled links −0.002).
> - *Let the data decide how strong each link should be* → it sets the links to almost zero in
>   three of four cases.
> - *Turn the links backwards, keep only one-way nudges, or cut every loop* → all score the same
>   as the real graph.
> - *Corrupt 40% of the link labels on purpose* → the score moves by less than 0.01. A method
>   whose result barely notices wrong links is not using the links.
> - *Ask the model again (fresh generations)* → the graph-vs-trees gap changes sign between
>   runs (+0.014, −0.011, +0.005): the small per-dataset differences are within this noise.
> - *Go back to the practice data* → even there, shuffled links scored as well as real ones (the
>   same weak check).
>
> One weakness was confirmed: if the same sentence appears several times, the graph counts it
> as several independent witnesses (its score moves by up to 0.72). Details: `05-results.md` §5.

---

## 9. What happens next

```mermaid
flowchart TD
    A["Main results on new data<br/>(done)"] --> B["Freeze results in the repo,<br/>record the outcome (done)"]
    B --> C["Secondary analyses<br/>(done)"]
    C --> D["Figures for the paper<br/>(4 done)"]
    E["Human audit<br/>(needs 2 annotators)"] --> F["Rewrite the manuscript<br/>as an analysis paper"]
    D --> F
    G["Licence email to the authors"] --> F
    F --> H["Mentor review,<br/>choose journal, submit"]
```

| Step | Who | GPU needed? |
|---|---|---|
| Freeze results, record the outcome in the decision log | Claude | No — **done** |
| Secondary analyses and figures | Claude | No — **done** |
| Look for the base paper's data | Claude | No — **done**: not public, must be requested |
| Name two annotators for the human audit | **You** | No |
| Licence email to the BTProp authors | **You** | No — **done**: they allow the prompts and sent their labelled data |
| Rewrite the manuscript | First draft **written** 2026-12-14; you and your mentor review it and fill the red placeholders | No |
| Choose the journal | **You with your mentor** | No |

**The working title:** *Does cross-sentence belief propagation help hallucination detection?
A controlled, pre-registered study of BTProp-style verifiers.*

**The one-line message:** *Joining a chatbot's sentences into a graph looked like it helped,
but on new data it gives no reliable gain — and a common way of testing such graphs can fail to
test anything when answers are short.*
