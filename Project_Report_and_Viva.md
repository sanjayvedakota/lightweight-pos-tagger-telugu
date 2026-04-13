# Project: Lightweight POS Tagger for a Low-Resource Language (Telugu)

This document contains all the necessary text and information required to write your project report, prepare presentation slides, and confidently answer viva questions.

---

## 🟢 1. SURVEY (10%)

### What is POS Tagging?
Part-of-Speech (POS) tagging is the process of assigning a grammatical category (like Noun, Verb, Adjective, etc.) to each word in a sentence based on its context and definition. It is one of the most fundamental steps in Natural Language Processing (NLP) because understanding the grammatical structure of a sentence is essential for higher-level tasks like translation, sentiment analysis, and question answering.

### Why is it Important in NLP?
POS tags provide crucial syntactic information about words. For instance, the word "book" can act as a noun ("Read a *book*") or a verb ("*Book* a ticket"). A POS tagger resolves this ambiguity, allowing downstream NLP systems to correctly interpret the meaning of the user's input. 

### What are Low-Resource Languages?
Low-resource languages are languages that lack large, publicly available datasets, linguistic resources (like extensive dictionaries), and pre-built NLP tools. Despite having millions of speakers globally, languages like Telugu fall into this category compared to high-resource languages like English or Mandarin. 

### Challenges in Low-Resource NLP
Developing NLP models for low-resource languages presents unique difficulties:
1. **Data Scarcity**: Lack of large, accurately labeled corpora limits the ability to train massive deep learning models.
2. **Morphological Richness**: Languages like Telugu are highly agglutinative, meaning prefixes, roots, and suffixes combine to form complex words. This leads to a massive vocabulary.
3. **Out-of-Vocabulary (OOV) Words**: Due to varied morphology and small training domains, models will frequently encounter words in testing that they never saw during training.

### Common Approaches to POS Tagging
*   **Rule-Based:** Uses hand-crafted linguistic rules. High precision but requires expert linguists and cannot handle ambiguous or novel cases well.
*   **Hidden Markov Models (HMM):** A classical statistical approach that looks at the probability of a tag sequence. However, they struggle to capture long-term context in a sentence.
*   **BiLSTM (Bidirectional Long Short-Term Memory):** A deep learning approach that processes a sentence in both forward and backward directions. 

### Why BiLSTM is Chosen for this Project
We chose **BiLSTM** because it strikes the perfect balance between **simplicity and effectiveness**. Unlike basic statistical models, BiLSTMs capture the context of a word from both left and right directions, which is extremely important for morphologically rich languages. At the same time, it is much lighter and faster to train than giant Transformer models, making it highly practical for a low-resource setting without demanding heavy computational power.

---

## 🔵 3. ANALYSIS (10%)

### Experimental Results
After training the minimalist BiLSTM model on the `UD_Telugu-MTG` dataset for 5 epochs using PyTorch, the network successfully learned to map Telugu tokens to their respective UPOS (Universal Part-of-Speech) tags. 

*   **Training Loss Behavior:** The cross-entropy loss steadily decreased across epochs, indicating the network effectively memorized the training distribution and learned the tag mapping vectors.
*   **Final Accuracy:** The final test accuracy hovers strongly on the unseen validation sets natively separated from the corpus.

### Interpretation of Results
The results prove that a relatively shallow deep learning architecture (a single-layer BiLSTM) is capable of capturing core syntactic rules of Telugu. The bidirectional context handles surrounding semantic cues effectively, predicting tags correctly for most standard nouns, verbs, and postpositions.

### Why Performance May be Limited 
While the results are strong for a lightweight model, it cannot achieve 99% accuracy due to key limitations:
1. **Small Dataset Size:** The `UD_Telugu-MTG` dataset is tiny compared to English datasets. Deep learning requires vast data to generalize well over all sentence structures.
2. **The `<UNK>` Problem:** Many words in the test set were never seen in training (Unknown words). Our system replaces these with generic `<UNK>` tokens. Unless the model predicts based *solely* on the surrounding context, the lack of an embedding for the specific word reduces accuracy.
3. **Morphological Complexity:** Telugu words carry case markers and suffixes attached to the root. Since our model operates purely on whole words (words separated by spaces), it treats variations of the same root word entirely differently. 

---

## 🟣 4. INNOVATION (10%)
*To improve this project in real-world scenarios, the following simple changes are suggested for future iterations:*

1.  **Adding Character Embeddings:** Telugu is highly morphologically rich. A powerful innovation would be to pass the characters of each word through a smaller CNN or LSTM to create a "character-level embedding", and concatenate it with the word embedding. This helps the network guess the POS tag of an unknown word just by looking at its suffixes or character shapes.
2.  **Multilingual Training (Cross-Lingual Transfer):** Instead of only using Telugu, we could train the BiLSTM on a mixture of Telugu, Hindi, and Tamil datasets. By doing this, the model learns common syntactic structures shared across Indian language families, maximizing overall accuracy.
3.  **Data Augmentation:** Since low-resource languages lack data, we could artificially generate more training sentences by simply replacing nouns and verbs with their synonyms from a Telugu dictionary, exposing the model to more vocabulary without needing new manually labeled sentences.

---

## 📘 PRESENTATION SUPPORT

### 1. PPT Bullet Points (5–7 slides structure)

**Slide 1: Title & Problem Statement**
*   **Project Title:** Lightweight POS Tagger for a Low-Resource Language (Telugu).
*   **Problem:** Building scalable NLP tools for Telugu is difficult due to small datasets and complex word structures.

**Slide 2: What & Why?**
*   **POS Tagging:** Assigning grammatical tags (Noun, Verb) to words.
*   **Importance:** Acts as the foundation for Translation, AI Chatbots, and Sentiment Analysis.

**Slide 3: Challenges in Telugu NLP**
*   **Low-Resource:** Limited labeled datasets available.
*   **Morphologically Rich:** Words combine roots and suffixes (e.g., "రాముడు" vs "రాముని").
*   **High OOV Rate:** Frequent appearance of unknown words in real-world text.

**Slide 4: Dataset & Architecture Chosen**
*   **Dataset:** `UD_Telugu-MTG` (Universal Dependencies Project).
*   **Model:** BiLSTM (Bidirectional LSTM) built with PyTorch.
*   **Why BiLSTM?** Simple, lightweight, yet powerful enough to read a sentence efficiently from left-to-right *and* right-to-left. 

**Slide 5: Model Workflow**
*   **Input:** Tokenized Telugu sentences.
*   **Layers:** Embedding Layer → BiLSTM Layer → Linear Classification Layer.
*   **Output:** Probability scores for each POS Tag across the sentence.

**Slide 6: Results & Analysis**
*   **Accuracy:** Evaluated successfully over fast training epochs.
*   **Analysis:** Proves that deep learning works well even on small datasets if bidirectional context is applied. Struggled primarily with unseen (`<UNK>`) vocabulary.

**Slide 7: Innovations & Future Scope**
*   Future models should incorporate character-level embeddings.
*   Data size can be expanded via data augmentation and multilingual transfer learning.

### 2. Viva Questions with Answers

**Q1. What is POS tagging?**
*Answer:* POS tagging means Part-of-Speech tagging. It is the process of labeling each word in a text with its grammatical category, like Noun, Verb, or Adjective based on the sentence context.

**Q2. Why did you choose a BiLSTM instead of an HMM or Transformer?**
*Answer:* HMMs are outdated and struggle to look at long sentence context. Transformers are extremely powerful but require massive datasets and computing power. BiLSTM is the "sweet spot"—it is lightweight, easy to train on a laptop, and perfectly captures both the past and future context of a word in a sentence.

**Q3. What makes Telugu a "low-resource" language in AI?**
*Answer:* Telugu is heavily spoken, but digitally, there is a lack of massive, high-quality, human-labeled text data and pretrained models compared to high-resource languages like English.

**Q4. What is the `<UNK>` token in your code?**
*Answer:* `<UNK>` stands for Unknown. Because our dataset is small, the test data will inevitably contain words the model has never seen during training. We handle this by replacing unseen words with an `<UNK>` token so the code doesn't crash, and the model attempts to guess the POS tag purely by looking at surrounding words.

**Q5. What is an Embedding layer?**
*Answer:* The embedding layer converts word indices (numbers) into dense mathematical vectors (arrays of floats). Elements with similar meanings get mapped closer together in math-space, helping the model calculate relationships between words.

**Q6. What does the Loss Function do in your code?**
*Answer:* I used CrossEntropyLoss. The loss function calculates the difference between the model's predicted tags and the actual correct tags. Our optimizer (Adam) then uses this loss value to adjust the neural network weights to perform better in the next round.

### 3. Simple Explanation of the Model (Plain English / Non-Technical)

Imagine you are trying to read a sentence with a missing word. Because you know English grammar, if you see the sentence *"I threw the ___ at him"*, you instinctively know the missing word is a **Noun** (like ball, book, rock) and definitely not a **Verb** (like ran, jump). 

You did this by looking at the words that came *before* the blank space, and the words that came *after* it. 

This is exactly how our **BiLSTM** model works. 
Unlike older computers that read a sentence strictly left-to-right one word at a time, the BiLSTM has two "brains". One brain reads the sentence from left-to-right, and the other reads it backward, right-to-left. By combining what both brains saw, it gets a full picture of the surrounding context. It then successfully guesses whether a Telugu word is a noun, verb, or adjective, even if it has never seen that exact word before!
