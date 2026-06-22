# Model Card: ParsBERT (Emotion Classification in Persian)

## Model Details

### Model Overview

Architecture

ParsBERT is a transformer based monolingual language model made for Persian. It uses the BERT-base architecture, so 12 transformer encoder layers, 12 self-attention heads, and a hidden size of 768, around 110 million parameters in total. It was first trained on a large Persian corpus to learn the context of words. To use it for emotion recognition, we fine-tuned the pre-trained ParsBERT on a labeled dataset with seven emotions: happiness, sadness, fear, anger, surprise, disgust, and neutral. We did this by adding a dense layer with softmax on top to output the class probabilities.

Purpose

My goal here was to build an emotion detection system for Persian text, which is a language that does not have many NLP tools. Multilingual models like mBERT usually do not do well on low-resource languages like Persian, so I picked ParsBERT (a monolingual model) because I expected it to catch the details of Farsi better. One reason is that Persian shares a lot of words with nearby languages and the same word can mean different things, which confuses multilingual models.

Emotion recognition in text has a lot of real uses. For example platforms like Instagram or Google use similar models to pick content, ads or recommendations based on the user mood. The same idea can help with ad targeting, like showing an ad at a moment when the user is happy or sad.

Development context

I assumed that monolingual pretraining gives a better language representation in a low-resource setting. ParsBERT was already trained on a big corpus but it was not made for emotion classification, so I fine-tuned it on our own Persian dataset annotated with emotions.

I started training with a small dataset, but the performance was poor, so I kept increasing the dataset size step by step to push up the accuracy and F1. This slow data expansion helped the model get better over time. The project also had the usual problems: not enough annotated data, limited compute, and limited time. Even so the result was decent for a seven-class problem in a low-resource language.

### Intended Use

This model is meant to detect emotions in Persian text and can be used in a few real situations. One main area is social media like Instagram or search engines like Google. When a user posts or searches something, the model can read the emotional tone of the text, and that emotion can be used to recommend related content or ads. For example if someone seems happy, the system could suggest cheerful ads or videos, and if someone seems sad or angry it could change what is shown. This can make ads more personal, because some ads work better at specific emotional moments.

Another use is analyzing user feedback, comments, or transcripts from interviews or customer service chats. By reading how people feel through their words, a company can respond better or understand public opinion. This is useful in marketing, media analysis, or customer support.

There are some limits though. The model is trained only on Persian, so it will not work well on other languages. It is also not meant for serious decisions in healthcare, law, or mental health without a human checking, because reading someone's emotion wrong could cause real harm. With that said, the model is still useful for understanding emotion in Persian text, especially because there are not many tools like this for low-resource languages like Farsi. It can help with content recommendation, ad targeting, and a deeper look at how users feel, which is valuable for companies working with Persian text.

## Model Type
Sequence classification transformer based on ParsBERT (a BERT variant pre-trained on Persian text).

## Model Version
Fine-tuned variant for 7-class Persian emotion classification using HuggingFace `AutoModelForSequenceClassification`.

## Dataset Details

For training we mostly used data collected from Twitter (now X), which was a good source because it had a wide range of writing styles: formal, informal, and semi-formal. This mix helped the model see how emotions are written in different ways. To make the dataset more diverse we also added transcripts from videos, which gave us spoken language turned into text. On top of that we generated synthetic sentences for each of the seven emotions so the model had balanced examples for all of them.

At first I tried to extract extra features like part-of-speech (POS) tags and the tokenized forms of the sentences, thinking they might help the model understand the sentence structure. But in practice these extra features added noise and the performance actually got worse. So I decided to train only on the raw text, which gave the best results.

Since Persian shares a lot of words with languages in nearby countries, we used a monolingual model instead of a multilingual one. Multilingual models sometimes confuse the meaning of shared words in different contexts, which leads to wrong emotion labels. Using a monolingual Persian model avoided that and gave more accurate results. The downside is that our dataset is only Persian, so it does not cover other languages or cultures, and the model may not work well on non-Persian or mixed-language text. We also had limited annotated data, so even though we tried to keep it diverse, it may not cover all dialects or regions equally.

## Performance Metrics and Evaluation

Our ParsBERT model got an overall accuracy of 56.65% across the seven emotion classes. It did well on strong emotions like anger and sadness, but it had trouble with the more subtle or overlapping ones like fear, disgust, and especially neutral, which often ended up as a catch-all for ambiguous inputs. The confusion matrix showed that anger was over-predicted, and short or vague sentences were often misclassified. Most of the mistakes came from word ambiguity, cultural expressions, and not enough emotional cues in short text. This tells us we need better context handling and class balancing in the next iterations.

## Explainability and Transparency

I tested three explainability methods on ParsBERT. The Gradient x Input method was useful to quickly see which tokens mattered, but the results were often noisy because even neutral words got high scores. The LRP method worked much better, since it highlighted the emotional words more clearly, closer to what a human would expect, and ignored the irrelevant tokens. Input perturbation gave another view by checking how the model confidence changes when you remove tokens. In some cases the confidence dropped a lot when a key emotional word was removed, which shows the model depends on it, while in other cases the confidence dropped slowly, meaning the model spread the importance over more tokens. Overall LRP gave the most understandable explanations, perturbation showed how stable the model is, and Gradient x Input, even if noisy, still helped for a first impression. Using them together gave us a full picture of how ParsBERT makes its predictions.

## Recommendations for Use
This model can be used where understanding emotion from text matters. One useful case is marketing, especially for companies that work with video content. For example if a company has videos of customer interviews or product reviews, the model can transcribe the audio to text and then read the emotional tone of each sentence. This helps the business understand how the audience feels and target ads better, without manually going through content like on Instagram. It helps brands reach the right audience at the right emotional moment, which is useful for engagement and sales.

There are some things to keep in mind though. First, the input quality matters a lot. If the audio is unclear or the transcription is wrong, the emotion prediction may not be reliable. Also, even if the model is powerful, it should be used responsibly. Since it picks up emotional signals from text, there is a risk of invading privacy if it is used without consent or in sensitive situations. Users should know that using AI this way can raise ethical questions, especially if it starts to feel like people are being constantly monitored. For that reason the model is best used in a controlled setting with clear user consent, not in places where privacy or safety could be at risk.

Overall this model is a useful tool for media companies, marketers, or content analysts who want to understand emotional responses in Persian media. It works best with good quality input and ethical usage rules.

## Sustainability Considerations
We trained the model on an NVIDIA L40S GPU, which is a server-grade card that draws around 350 watts. Since we only fine-tuned an existing model (ParsBERT) and kept training to one hour, the total energy use was fairly low, about 0.35 kWh. Based on the average European energy mix, this is around 0.14 kg of CO2.

To keep the impact low, we used a pre-trained model instead of training from scratch, which saves a lot of energy and compute. For future work or deployment, I would recommend using lower-power GPUs for inference, trying model compression like quantization, and running training on servers powered by renewable energy when possible.

| Metric               | Value (Est.)                     |
| -------------------- | -------------------------------- |
| GPU Used             | NVIDIA L40S                      |
| Training Time        | 1 hour                           |
| Power Consumption    | ~0.35 kWh                        |
| Estimated CO2 Output | ~0.14 kg CO2 (based on EU average) |
| Training Type        | Fine-tuning a pre-trained model  |

## Contact and Repository
Model developed by Group 15, BUas AI & Data Science Year 2 (2025).
Repository: [Link to group GitHub repository here]
Error analysis: [Task 9](https://github.com/BredaUniversityADSAI/fae2-nlpr-group-group-15-1/tree/main/Error%20Analysis)
XAI & Interpretability: [Task 10](https://github.com/BredaUniversityADSAI/fae2-nlpr-group-group-15-1/tree/main/XAI)

This model card was prepared following the ideas from "Model Cards for Model Reporting" (Mitchell et al., 2019).
