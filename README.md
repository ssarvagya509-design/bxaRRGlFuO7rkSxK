The project uses the TIMIT dataset to generate fake audio through XTTS and Whisper and then uses the same data for fake audio detection using a Random Forest classifier. The Word Error Rate (WER) is used as the evaluation metric for the fake audio generation stage, while the F1 score is used for the fake audio detection stage. The overall WER is approximately 0.074, while the F1 score reaches 96.39%.

The model first samples from the TIMIT dataset, as using the full dataset is computationally expensive. A total of 460 audio files were used in the project. For each iteration, one audio file is selected as the source. A random target speaker and a donor text are then chosen from the sampled pool. XTTS is used to synthesize speech using the donor text in the target speaker’s voice. The generated audio is then transcribed using Whisper, and the WER is computed by comparing the synthesized text with the transcription. This process produces a pair consisting of real audio and fake (synthetically generated) audio, where both the speaker and the spoken content differ.

The dataset is split into training, validation, and test sets. The results for the voice generation stage are as follows:

TRAIN METRICS
{
"attempted": 150,
"success": 150,
"failed": 0,
"mean_wer": 0.0608,
"median_wer": 0.0,
"std_wer": 0.1842
}

VAL METRICS
{
"attempted": 40,
"success": 40,
"failed": 0,
"mean_wer": 0.0413,
"median_wer": 0.0,
"std_wer": 0.0860
}

TEST METRICS
{
"attempted": 40,
"success": 40,
"failed": 0,
"mean_wer": 0.0747,
"median_wer": 0.0455,
"std_wer": 0.0895
}

Following this, a dataset of 230 pairs is created from the generated outputs. Each pair contains one real and one fake audio sample. A binary classification dataset is then constructed, where label 1 corresponds to real audio and label 0 corresponds to fake audio.

For each audio file, quantitative acoustic features are extracted, including zero-crossing rate, RMS energy, spectral centroid, spectral bandwidth, spectral rolloff, and MFCC statistics (mean and standard deviation). These features are used to represent the audio signals numerically.

A Random Forest classifier is then trained using the extracted features, with separate train, validation, and test splits. The results are as follows (1 represents real audio and 0 represents fake audio):

VALIDATION
F1 score : 0.9268
Accuracy : 0.925

Validation classification report:
precision    recall  f1-score   support

```
       0     0.9474    0.9000    0.9231        40
       1     0.9048    0.9500    0.9268        40

accuracy                         0.9250        80
```

macro avg     0.9261    0.9250    0.9250        80
weighted avg     0.9261    0.9250    0.9250        80

TEST
F1 score : 0.9639
Accuracy : 0.9625

Test classification report:
precision    recall  f1-score   support

```
       0     1.0000    0.9250    0.9610        40
       1     0.9302    1.0000    0.9639        40

accuracy                         0.9625        80
```

macro avg     0.9651    0.9625    0.9624        80
weighted avg     0.9651    0.9625    0.9624        80


