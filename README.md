## Team and my contribution

A 3-person group project with Nika Soleimanzadeh and Asma Moghimi. My part was the speech-to-text stage (downloading audio, comparing AssemblyAI and Whisper large-v3 by word error rate), a TF-IDF and logistic-regression baseline, and the ParsBERT model card. The translation, error-analysis, XAI and prompt-engineering notebooks were done by my teammates.

---

# NLP Emotion Pipeline (Persian) - Group 15

This is our Year 2 Block A group project for the NLP module at BUas. The idea is a full pipeline that takes a Persian video or audio, turns the speech into text, translates it to English, and then predicts the emotion of each sentence across 7 classes: happiness, sadness, fear, anger, surprise, disgust, and neutral.

It is a 3-person project. The folders are split by task, so each stage of the pipeline has its own notebooks and a short README where needed. The end-to-end script that chains everything together is in `pipeline/pipeline.py`.

## My part

I owned three pieces of this project.

- Speech to text (`Audio to text/`): downloading and trimming the audio, transcribing Persian with both AssemblyAI Universal-2 and Whisper large-v3, then preparing the files so we could score Word Error Rate (WER) by hand and pick the better tool for the pipeline.
- Emotion classification models (`Task_6/`): I trained and compared several models for the 7-class task, a classic TF-IDF + logistic-regression baseline, an LSTM/RNN, a fine-tuned ParsBERT, and XLM-RoBERTa large. I also tried adding part-of-speech tags as an extra feature, but it hurt the results, so I dropped it and kept raw text.
- The ParsBERT model card (`Task_11/Parsbert__model_card.md`).

The other parts (data quality report, machine translation, error analysis, XAI, and the final combined pipeline wiring) were done by my teammates.

## Speech to text: how I did it and why

The input to the whole pipeline is a Persian video, usually a long YouTube clip, so the first problem was just getting clean audio out of it.

In `Audio to text/extract audio.ipynb` I wrote a `download_youtube_audio` helper using `pytubefix` to pull the audio-only stream, then `pydub` (backed by ffmpeg) to trim a fixed window out of the long video and export it as mp3. I trimmed because the source videos are long podcasts and movie clips, so I took fixed 20-minute windows (for example minutes 20 to 40 of one clip) to keep transcription cost and time reasonable. The window bounds are passed in milliseconds and clamped to the real length so a bad range fails loudly instead of producing garbage.

For transcription I built two paths so I could compare them on the exact same audio:

- AssemblyAI: `assemblyai_to_csv` / `assemblyai_to_excel` call the AssemblyAI Transcriber with `language_code="fa"`, punctuation and speaker labels on. When speaker utterances are available I use them directly, otherwise I fall back to a Persian-aware sentence split (regex on `. ! ? ؟ …`). Output is one sentence per row, saved as UTF-8 with BOM so Persian renders correctly in Excel on Windows.
- Whisper: `whisper_to_csv` loads `openai-whisper` large-v3 and transcribes with `language="fa"`, `temperature=0.0`, `beam_size=5` for deterministic output, one row per Whisper segment.

The API key is never hardcoded. The notebooks read `ASSEMBLYAI_API_KEY` from the environment.

### The WER comparison (Task 3)

To decide which transcriber to keep, I did a real Word Error Rate measurement instead of eyeballing it. In `Audio to text/Task3/task3_prepare_stt_metri6.ipynb` I take the AssemblyAI and Whisper transcripts of the same clip and build annotation sheets with empty `S` (substitutions), `I` (insertions), `D` (deletions) columns, an automatic token count `T`, and an `Annotator` column that splits the lines across the three of us (60 lines each, 180 total). We then filled in S, I, D by hand against the ground truth.

WER is `(S + I + D) / N`, where N is the number of tokens in the ground truth. Punctuation was not counted as a token, and ZWNJ or spelling differences were counted as substitutions. The results:

- Whisper large-v3: S=314, I=23, D=45, N=845, WER = 45.2%
- AssemblyAI: S=585, I=148, D=195, N=1274, WER = 72.8%

So Whisper was much better on our Persian conversational audio (45.2% vs 72.8%), and 45.2% lines up reasonably with the Whisper paper numbers for Persian (their Small model is 55.8%, Medium 41.0%). Because of this, the team kept Whisper for the production pipeline. The final `pipeline/pipeline.py` runs `faster-whisper` with `language="fa"` and VAD filtering for the speech-to-text step.

## Emotion models (Task 6): what I tried

The task is 7-class single-label emotion classification on Persian sentences. I worked through this in stages, from a cheap baseline up to transformers.

### TF-IDF + logistic-regression baseline

In `Task_6/Machine learning/Task_6(ML).ipynb` I built the classic baseline first, to have a number to beat. The dataset starts as multi-label emotion scores, so I collapsed it to a single label by taking the argmax of the emotion columns and mapping the all-zero rows to `neutral`. I cleaned the text (stripped @mentions, Latin letters, extra spaces) and did Persian normalization (Arabic Yeh and Kaf to the Farsi forms, removing tatweel).

For features I used a character-level TF-IDF (`analyzer="char"`, 3 to 5 grams, up to 10000 features), which works better than word-level on Persian because of the heavy inflection and spacing issues. On top of that I ran multinomial logistic regression. On a roughly 30000-sentence dataset (6000 held out for test) the best baseline reached about 32% accuracy, with `neutral` doing well (it is the majority class) and the rare emotions like `surprise` barely predicted.

I also tried to push the macro-F1 up with class balancing, manual class weights, ComplementNB, MultinomialNB, and LinearSVC with grid search. Forcing balance lifted the rare classes a little but dropped overall accuracy (down to about 17 to 25%), and macro-F1 stayed around 0.17 to 0.18. The honest takeaway: a linear model on sparse n-grams cannot really separate 7 emotions in Persian, which is exactly why we moved to transformers.

### ParsBERT (the model we kept)

The best model was a fine-tuned ParsBERT (`HooshvareLab/bert-base-parsbert-uncased`), a monolingual Persian BERT. I picked a monolingual model on purpose: multilingual models like mBERT tend to confuse Persian words that are shared with nearby languages, and I expected a Persian-only model to read the tone better.

In `Task_6/bestmodel/Transformers_ParsBert_bestmodel.ipynb` I fine-tune it with `TFAutoModelForSequenceClassification` (7 labels), max length 128, batch size 16, learning rate 2e-5 with warmup, up to 5 epochs with early stopping on validation loss. I computed balanced class weights and passed them into training because `neutral` and `anger` dominate the data.

The training set is about 50000 Persian sentences (mix of Twitter/X text, video transcripts, and some synthetic balancing). I evaluated two ways:

- An internal stratified test split: 51.3% accuracy, 0.515 weighted F1 over 9923 sentences.
- An external held-out test set of 1151 sentences (relabeled from a separate emotion dataset): 56.0% accuracy, 0.552 weighted F1.

This 56.65% external accuracy is the headline number in the model card. It does well on strong emotions (happiness precision 0.82, fear and sadness F1 around 0.60), and struggles with `disgust` (F1 0.20) and short or vague sentences, with `neutral` acting as a catch-all.

### XLM-RoBERTa large experiments

I also tried `xlm-roberta-large` in `Task_6/XLM-Large/`, fine-tuned with the HuggingFace `Trainer` (max length 256, lr 2e-5, batch size 32). On the same external test set the best text-only run landed around 55 to 56% accuracy, very close to ParsBERT but a much heavier model. I tried merging extra data (ArmanEmo plus our own sets) and adding POS tags as a text feature; POS either did nothing or, in one run, collapsed the model to 13% accuracy. That confirmed the model-card decision to train on raw text only. Because ParsBERT was lighter and matched XLM on accuracy, the team kept ParsBERT.

## Tech stack

- Audio and STT: `pytubefix`, `pydub` + ffmpeg, `openai-whisper` (large-v3), `assemblyai`, `faster-whisper` (in the final pipeline)
- Classic ML: `scikit-learn` (TfidfVectorizer, LogisticRegression, LinearSVC, Naive Bayes), `scipy` sparse matrices, `stanza` for Persian POS tagging
- Transformers: `transformers`, `torch`, `tensorflow` (ParsBERT fine-tuning), `sentencepiece` for the XLM tokenizer
- Data: `pandas`, `numpy`, openpyxl for the Excel annotation sheets

## Results, stated honestly

- STT on Persian: Whisper large-v3 won clearly, 45.2% WER vs 72.8% for AssemblyAI, so Whisper is what the pipeline uses.
- Emotion classification: the TF-IDF + logistic-regression baseline tops out around 32% accuracy. Fine-tuned ParsBERT reaches about 56% accuracy / 0.55 weighted F1 on the external test, which is decent for a 7-class problem in a low-resource language but far from solved. XLM-RoBERTa large was about the same accuracy for a lot more compute.
- Main weaknesses: subtle and overlapping emotions (fear, disgust), short sentences with few emotional cues, and `neutral` soaking up ambiguous inputs. Errors mostly come from word ambiguity and cultural expressions. Better context handling and class balancing are the obvious next steps.

## How to run

Most of the work is in Jupyter notebooks, so you open them and run the cells top to bottom.

1. Make a virtual environment and install the deps for the part you want, for example the speech-to-text stage:

   ```bash
   pip install -r "Audio to text/requirements.txt"
   ```

2. Copy `.env.example` to `.env` and fill in your own keys. The STT notebooks read `ASSEMBLYAI_API_KEY`, and the prompt-engineering notebook reads `LLM_API_BASE` / `LLM_API_TOKEN`. Nothing is hardcoded, it all comes from the environment.

3. For the audio steps you also need `ffmpeg` installed and on your PATH (the notebooks fall back to `C:\ffmpeg\bin\` on Windows if it is not found automatically).

4. The transformer notebooks (ParsBERT, XLM-RoBERTa) really want a GPU. I trained ParsBERT on an NVIDIA L40S in about an hour. The datasets, audio files, and trained model weights are not all committed to the repo, you point the notebooks at your own copies.

The end-to-end script is in `pipeline/pipeline.py` (see `pipeline/README.md`).

## Key files for my part

```
Audio to text/
  extract audio.ipynb              # download + trim audio, AssemblyAI + Whisper transcription
  task 2 and 3 code.ipynb          # same flow exported to Excel, per sentence
  Task3/
    task3_prepare_stt_metri6.ipynb # build the WER annotation sheets (S/I/D/T)
    Task 3_Word Error Rate (WER).pdf
  requirements.txt
Task_6/
  Machine learning/Task_6(ML).ipynb        # TF-IDF + logistic-regression baseline
  bestmodel/Transformers_ParsBert_bestmodel.ipynb  # final ParsBERT fine-tune
  XLM-Large/Text.ipynb                     # XLM-RoBERTa large, text only
  XLM-Large/text+pos.ipynb                 # XLM-RoBERTa with POS feature (dropped)
Task_11/
  Parsbert__model_card.md          # the model card I wrote
```
