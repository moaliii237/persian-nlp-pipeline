## Team and my contribution

A 3-person group project with Nika Soleimanzadeh and Asma Moghimi. My part was the speech-to-text stage (downloading audio, comparing AssemblyAI and Whisper large-v3 by word error rate), a TF-IDF and logistic-regression baseline, and the ParsBERT model card. The translation, error-analysis, XAI and prompt-engineering notebooks were done by my teammates.

---

# NLP Emotion Pipeline (Persian) - Group 15

This is our Year 2 Block A group project for the NLP module at BUas. The idea is a full pipeline that takes a Persian video or audio, turns the speech into text, translates it to English, and then predicts the emotion of each sentence (happiness, sadness, fear, anger, surprise, disgust, neutral).

It is a 3-person project. The folders are split by task, so each part of the pipeline has its own notebooks and a short README where needed.

## My part

I worked mainly on:

- Speech to text (`Audio to text/`): downloading the audio from YouTube, then transcribing the Persian audio with both AssemblyAI and Whisper, and preparing the files for Word Error Rate (WER) scoring. I compared the two STT tools to see which one was better for Persian.
- Emotion classification models (`Task_6/`): I trained and compared a few models for the 7-class emotion task, including classic ML, an LSTM/RNN, ParsBERT (a Persian BERT), and XLM-RoBERTa large. I also tried adding POS tags as an extra feature, but it made things worse, so I dropped it and kept raw text.
- The ParsBERT model card (`Task_11/Parsbert__model_card.md`).

The other parts (data quality report, machine translation, error analysis, XAI, the final combined pipeline) were done by my teammates.

## How to run

Most of the work is in Jupyter notebooks, so you mostly open them and run the cells.

1. Make a virtual environment and install the deps for the part you want, for example:

   ```bash
   pip install -r "Audio to text/requirements.txt"
   ```

2. Copy `.env.example` to `.env` and fill in your own keys. The STT notebooks read `ASSEMBLYAI_API_KEY` and the prompt engineering notebook reads `LLM_API_BASE` / `LLM_API_TOKEN`. Nothing is hardcoded, it all comes from the environment.

3. Open the notebook for the task and run it top to bottom. For the audio steps you also need `ffmpeg` installed.

The end-to-end script is in `pipeline/pipeline.py` (see `pipeline/README.md`).

## Result

The best emotion model we got was the fine-tuned ParsBERT, around 56.65% accuracy on the 7 classes. It does well on strong emotions like anger and sadness, but struggles with the subtle ones (fear, disgust) and with short or vague sentences. For STT on Persian, Whisper large-v3 gave us the cleaner transcripts. More details are in each task folder and in the model card.
