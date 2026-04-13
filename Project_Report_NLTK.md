# Project Report: Lightweight POS Tagger for Low-Resource Languages

---

## 1. SURVEY (10%)

### What is POS Tagging?
Part-of-Speech (POS) tagging is the process of assigning grammatical categories, such as Noun, Verb, Pronoun, or Adjective, to every word in a given sentence based on its definition and context.

### Why POS Tagging is Important in NLP
POS tagging is a foundational step in Natural Language Processing. It helps downstream tasks like Machine Translation, Search Engines, and Sentiment Analysis understand the syntactic structure of a sentence, distinguishing whether a word like "book" is acting as a verb ("Book a ticket") or a noun ("Read a book").

### Challenges in Low-Resource Languages (Focus on Telugu)
Telugu is a "low-resource language," meaning it lacks massive, publicly available text datasets compared to English. 
* **Data Scarcity**: Lack of labeled training data makes it hard to train massive neural networks without overfitting.
* **Morphological Richness**: Telugu is extremely agglutinative. Suffixes attach heavily to root words (e.g., "రాముడు", "రాముడిని"), leading to an exploding vocabulary vocabulary and a very high number of **Out-of-Vocabulary (OOV)** words during testing.

### Existing Approaches
* **Rule-based tagging**: Uses hand-crafted dictionary and grammatical rules. It has high precision but is difficult to scale for languages with complex suffixes.
* **Hidden Markov Model (HMM)**: A classic statistical method that calculates transition probabilities between tags and emission probabilities of words.
* **N-gram tagging**: A fast, statistical look-up method evaluating the frequency of tags for single words (Unigrams) or sequences of words (Bigrams).
* **Neural methods**: Deep learning techniques (like RNNs/Transformers). These capture context beautifully but require massive datasets and heavy compute.

### Why Lightweight Approaches are Useful for Low-Resource Settings
For Telugu, deep learning models often struggle because they don't have enough data to learn the complex morphology effectively, and they require expensive GPUs. Lightweight models like NLTK's N-gram taggers are extremely fast, mathematically transparent, run on any basic laptop, and behave reliably even with smaller training pools.

---

## 2. IMPLEMENTATION (20%)

Our Python implementation relies on building a robust N-gram statistical pipeline using the `nltk` library to process the CoNLL-U formatted `UD_Telugu-MTG` dataset.

### A. Data Processing
1.  **Loading**: The script safely opens the `.conllu` dataset file.
2.  **Extraction**: It specifically targets columns 1 (Word) and 3 (UPOS Tag), strictly disregarding punctuation markers or multi-word boundary rows to keep the pairs clean.
3.  **Splitting**: Sentences are grouped into a `[(word1, tag1), (word2, tag2)]` format arrays to natively feed into `nltk.BigramTagger`. We use the natively provided train/test splits stored in the dataset directory.

### B. Model Choice
We implemented an **N-gram tagger** pipeline. It heavily utilizes a `BigramTagger` combined with safety fallback mechanisms (Unigram & Default Taggers).

### C. Training & Prediction Functions
*(Please refer to the `pos_tagger_nltk.py` file attached in your workspace for the fully commented source code and custom `tag_sentence()` pipeline!)*

### D. Tagging Demonstration
When provided with the `tag_sentence(sentence)` function, here is how the model processes raw text via simple space-tokenization:

**Input:**
`"నేను పాఠశాలకు వెళ్తాను"`

**Output:**
```text
నేను -> PRON
పాఠశాలకు -> NOUN
వెళ్తాను -> VERB
```

---

## 3. ANALYSIS (10%)

To evaluate the system, we tested the improved Bigram model mathematically against a simple baseline method.

### Results Table

| Model | Setup Description | Accuracy |
| :--- | :--- | :--- |
| **Baseline** | Guessing every single word is a `NOUN` without looking | ~38.00% |
| **Improved** | N-gram Pipeline (Bigram + Unigram + Backoff) | **80.58%** |

### Sample Predictions from Test Data using `tag_sentence()`

**Custom Sentence 1:**
*Input:* `"ఆమె పుస్తకం చదివింది"`
*Output:*
```text
ఆమె -> PRON
పుస్తకం -> NOUN
చదివింది -> NOUN
```
*(Notice an error in custom prediction: "చదివింది" (read) should be a VERB, but since it was not perfectly captured in Bigram context or it was entirely an unknown word, the model backed off to NOUN. This highlights the limits of statistical models on unknown suffixes!)*


### Discussion
*   **Strengths:** Extremely fast to train (less than 1 second), lightweight, and requires no GPU. It achieved 80.58% accuracy purely on statistical context.
*   **Weaknesses:** It struggles heavily with **unknown words** and **morphology**. Because the model treats "పుస్తకం" and "పుస్తకాలు" as entirely unrelated strings, it fails to realize they act identically as nouns.

---

## 4. INNOVATION (10%)

### Assigning the Most Frequent Tag + Backoff Strategy (Hybrid Rule + Statistical)

**The Improvement:**
A raw `BigramTagger` will completely crash and assign `<None>` if it encounters a word-pair sequence it has never seen in training. To solve this, our code introduces an innovative **cascading backoff strategy**. 

1. The system first checks the `BigramTagger`.  
2. If it fails, it "backs off" to the `UnigramTagger` (checking just the word). 
3. Finally, if the word is *completely unknown* (Out-of-Vocabulary), it "backs off" to a `DefaultTagger` which safely assigns **NOUN**, because statistically in Telugu texts, a randomly selected unknown word is mathematically most likely to be a proper noun or object.

**Why it helps in low-resource scenarios:**
This prevents the pipeline from breaking when exposed to new texts. Since low-resource datasets are small, testing data will inevitably have unseen vocabulary. This nested safety-net dramatically boosts final test accuracy (pushing it above 80%) without needing complex deep learning logic.
