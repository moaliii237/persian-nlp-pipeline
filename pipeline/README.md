#  -NLP Emotion Classification Pipeline

This project implements an **end-to-end NLP pipeline** for processing raw video/audio, transcribing speech, translating non-English text into English, and classifying emotions.  
The final output is a CSV file containing:

Start Time | End Time | Sentence | Translation | Emotion



---

##  Pipeline Steps

1. **Audio Extraction**  
   - Extract audio from the input video using `ffmpeg`.  
   - Output format: mono, 16kHz, WAV.

2. **Speech-to-Text (ASR)**  
   - Transcribe the extracted audio into text using **faster-whisper** (optimized Whisper).  
   - Language: Persian (fa).  

3. **Machine Translation**  
   - Translate Persian text into English using a **fine-tuned mT5 model**.  
   - This ensures the text is available in English for emotion classification.

4. **Emotion Classification**  
   - Classify the emotion of each translated sentence using a Hugging Face model:  
     [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base).  
   - Example emotions: `neutral`, `happiness`, `anger`, `sadness`, etc.

5. **Final Output**  
   - Save results in a CSV file with the following columns:  
     - Start Time  
     - End Time  
     - Sentence (Persian)  
     - Translation (English)  
     - Emotion  

---

##  Project Structure

project/
  pipeline.py        # Main pipeline script
  requirements.txt   # Dependencies
  README.md          # Project documentation
  data/
    input.mp4        # Example input video
    output.csv       # Example output file



---

##  Installation

1. Clone the repository or copy the project files.

2. Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows


pip install -r requirements.txt






 Usage
Run the pipeline on a video file:

python pipeline.py \
  --input data/input.mp4 \
  --output data/output.csv \
  --model ./results_mt5_finetuned/checkpoint-3125


python pipeline.py \
  --input data/input.mp4 \
  --output data/output.csv \
  --model ./results_mt5_finetuned/checkpoint-3125





 Example Output
Start Time,End Time,Sentence,Translation,Emotion
0.00,2.00,"سلام به همه","Hello everyone","neutral"
2.00,5.00,"خیلی خوشحالم اینجا هستم","I am very happy to be here","happiness"
5.00,8.00,"امروز درباره پروژه صحبت می‌کنیم","Today we will talk about the project","neutral"


 Requirements.txt

torch
transformers
pandas
faster-whisper
ffmpeg-python
datasets
evaluate
rich
matplotlib



 Notes
Make sure ffmpeg is installed (the pipeline uses the static binary from imageio-ffmpeg).
GPU (CUDA) is recommended for faster inference, but CPU is also supported.
The translation step requires a fine-tuned mT5 model. Provide the path to your trained checkpoint via --model.






