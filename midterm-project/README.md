# Filipino Hate Speech Detection: BiLSTM vs. RoBERTa-Tagalog - Group 10

**Members:** Daminar, Danganan, Macalangan

**CSC173 Intelligent Systems: Midterm Project**

**Student:** Yusuf Ali M. Macalangan, 2022-0138

This project compares two binary classifiers that flag hate speech in Filipino, English and Taglish social media posts about Philippine elections:

1. **BiLSTM baseline**: a small recurrent model trained from scratch.
2. **RoBERTa-Tagalog-base**: a pretrained transformer ([`jcblaise/roberta-tagalog-base`](https://huggingface.co/jcblaise/roberta-tagalog-base)) fine-tuned on the same data.

Both models use the same data splits, the same 64-token input limit, the same model-selection rule (lowest validation loss) and the same 0.5 decision threshold, so the comparison is fair.

All the code is in one Colab notebook: [CSC173_HateSpeechDetection.ipynb](CSC173_HateSpeechDetection.ipynb).

---

## Dataset

[`mapsoriano/2016_2022_hate_speech_filipino`](https://huggingface.co/datasets/mapsoriano/2016_2022_hate_speech_filipino) on Hugging Face: tweets from the 2016 and 2022 Philippine elections, labeled `0` (not hate speech) or `1` (hate speech).

### Preprocessing

1. **Merge.** The original train, validation and test splits (27,383 rows in total) are combined into one pool, and the data is then split again.
2. **Clean.** The text is lowercased. URLs are removed, `[USERNAME]` and `@mentions` become `@user`, the `#` is dropped from hashtags (the word stays), and characters repeated three or more times are cut to two (`hahahaaaa` becomes `hahahaa`).
3. **Deduplicate.** After cleaning there are 26,941 unique texts. 326 texts appear more than once and 23 of them have conflicting labels. Each duplicated text gets its majority label, and the 23 exact ties are dropped, leaving **26,918 texts**.
4. **Balance and split.** Both classes are cut to the size of the minority class (13,308), then split 80/10/10 per class:

| Split | Rows | Not hate (0) | Hate (1) |
|---|---|---|---|
| Train | 21,292 | 10,646 | 10,646 |
| Validation | 2,662 | 1,331 | 1,331 |
| Test | 2,662 | 1,331 | 1,331 |

The 302 hate-class rows left over after balancing are saved separately as `extra_test.csv`.

---

## Models

### BiLSTM baseline (TensorFlow/Keras)

| Setting | Value |
|---|---|
| Tokenizer | Keras `Tokenizer`, 5,000-word vocabulary, `<OOV>` token, fit on train only |
| Architecture | Embedding (64) → Bidirectional LSTM (64) → Dropout 0.5 → Dense 32 (ReLU) → Dropout 0.3 → Dense 1 (sigmoid) |
| Regularization | L2 (1e-4) on the LSTM and dense layers |
| Optimizer | Adam, learning rate 5e-4, binary cross-entropy |
| Training | Up to 15 epochs, batch size 32, early stopping on `val_loss` (patience 2) |
| Size | 390,209 parameters, 4.7 MB |

### RoBERTa-Tagalog-base (PyTorch / Hugging Face Transformers)

| Setting | Value |
|---|---|
| Base model | `jcblaise/roberta-tagalog-base` with a 2-class classification head |
| Max length | 64 tokens (5.1% of training texts are truncated) |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01, warmup over 10% of the steps |
| Training | Up to 5 epochs, batch size 32, FP16 on GPU, early stopping on `eval_loss` (patience 2) |
| Size | 109,083,650 parameters, 436 MB |

---

## Results

### Validation set

| Metric | BiLSTM | RoBERTa-Tagalog |
|---|---|---|
| Macro F1 | 0.8469 | **0.8751** |
| Accuracy | 84.71% | **87.53%** |
| Precision (hate) | 0.8208 | **0.8466** |
| Recall (hate) | 0.8881 | **0.9166** |
| ROC-AUC | 0.9320 | **0.9504** |
| False positive rate | 19.38% | **16.60%** |
| Best epoch | 2 | 2 |
| Training time | **118 s** | 408 s |
| Inference latency | 0.99 ms/comment | 0.94 ms/comment |

### Test set (held out until the end, evaluated once)

| Metric | BiLSTM | RoBERTa-Tagalog |
|---|---|---|
| Accuracy | 0.8358 | **0.8670** |
| Macro F1 | 0.8355 | **0.8668** |
| Precision (hate) | 0.8087 | **0.8404** |
| Recall (hate) | 0.8798 | **0.9061** |
| F1 (hate) | 0.8427 | **0.8720** |
| ROC-AUC | 0.9214 | **0.9452** |
| False positive rate | 0.2081 | **0.1721** |
| Confusion matrix (TN / FP / FN / TP) | 1054 / 277 / 160 / 1171 | 1102 / 229 / 125 / 1206 |

### Is the difference significant?

- **McNemar's exact test:** RoBERTa alone is correct on 200 test examples and the BiLSTM alone on 117, **p < 0.0001**.
- **Paired bootstrap (2,000 resamples) of the macro-F1 difference:** RoBERTa minus BiLSTM is **+0.0312**, with a 95% confidence interval of **[+0.0177, +0.0449]**. The interval does not include 0.

RoBERTa-Tagalog is better than the BiLSTM on every quality metric, and the difference is statistically significant. The cost is a model about 280 times larger and about 3.5 times longer to train. Inference latency per comment is about the same on a GPU.

### Error analysis

Both models tend to:
- **Over-flag posts that only name a politician** (for example "binay na yan hahahahahaha" or "mar roxas magtago kana"). The training data seems to tie candidate names closely to the hate label.
- **Miss hate that is sarcastic or indirect**, or that is written as a news-style sentence.
- Have **higher recall than precision**: they flag too much rather than too little, and about 17–21% of safe posts are flagged.

The interactive demo shows the same weakness with negation and keywords. "this is not a hate speech" is classified as hate speech (P = 0.70), and so is "i hate myself" (P = 0.96).

---

## Notebook structure

| Section | What it does |
|---|---|
| **Data Preprocessing** | Downloads the dataset, then cleans, deduplicates, balances and splits it, and saves the CSV files to Google Drive |
| **BiLSTM model validation** | Trains the BiLSTM, saves the model and tokenizer, and reports validation metrics and sample errors |
| **RoBERTa-Tagalog-Base Model** | Fine-tunes RoBERTa, saves the best checkpoint, and reports validation metrics and sample errors |
| **Test Evaluation** | Loads both saved models, evaluates them once on the test set, and runs McNemar's test and the bootstrap |
| **Interactive demo** | Type a comment and the fine-tuned RoBERTa model classifies it |

## How to run

1. Open [CSC173_HateSpeechDetection.ipynb](CSC173_HateSpeechDetection.ipynb) in **Google Colab** with a **GPU runtime** (RoBERTa fine-tuning took about 7 minutes on a GPU).
2. Run the cells in order. The first cell mounts Google Drive and creates this folder:
   ```
   /content/drive/MyDrive/HateSpeechDetectionTEST/
   ├── dataset/   train.csv, val.csv, test.csv, extra_test.csv
   ├── models/    bilstm_baseline.keras, bilstm_tokenizer.pkl, roberta_tagalog_hatespeech/
   └── results/   validation predictions, test_predictions.csv, test_metrics.csv
   ```
   Change `PROJECT_DIR` in each cell to save somewhere else.
3. Every cell sets the random seed to `42`, so the results can be reproduced. Small differences may remain because of GPU nondeterminism.

**Main libraries:** `datasets`, `pandas`, `scikit-learn`, `tensorflow`, `torch`, `transformers`, `accelerate`, `scipy`.

## Limitations

- The data covers only election-period political tweets, so the models may not work as well on other topics or platforms.
- Balancing the classes drops 302 hate-class rows from training. The test set is also balanced (50/50), which is unlikely to match how often hate speech appears in real posts.
- The 0.5 threshold was not tuned. Raising it would lower the false positive rate but also lower recall.
- Both models depend on keywords and candidate names. They do not handle negation, sarcasm or self-directed statements well.
