# 💬 Sentiment Analysis with LSTM and BERT

Predict whether a movie review is **Positive** or **Negative** with two deep-learning approaches side by side:

- **LSTM**: a stacked recurrent network trained from scratch with a Keras tokenizer.
- **BERT**: `bert-base-uncased` fine-tuned for binary classification with Hugging Face Transformers.

Both come with a command-line predictor and a **Streamlit** web app.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14-FF6F00?logo=tensorflow&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.39-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## 📂 Project structure

```
.
├── lstm/
│   ├── data/IMDB.csv          # IMDB 50K movie reviews
│   ├── model/                 # trained model + tokenizer (included)
│   ├── train.py               # train the LSTM model
│   ├── predict.py             # predict from the command line
│   ├── app.py                 # Streamlit web app
│   └── requirements.txt
└── bert/
    ├── data/IMDB.csv
    ├── train.py               # fine-tune BERT (creates model/)
    ├── predict.py
    ├── app.py
    └── requirements.txt
```

## 📊 Dataset

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews): 50,000 reviews labelled `positive` or `negative`, split 80/20 into train and test sets.

## 🧠 Models

| | LSTM | BERT |
| :--- | :--- | :--- |
| Input | Top 10,000 words, padded to 200 tokens | WordPiece tokens, max length 128 |
| Architecture | Embedding (128) → LSTM (64) → Dropout → LSTM (32) → Dropout → Dense (sigmoid) | `bert-base-uncased` + classification head (2 labels) |
| Training | 5 epochs, batch 64 | 3 epochs, batch 8, Adam lr 2e-5 |

## 🚀 Getting started

```bash
git clone https://github.com/VIKRAM-009/sentiment-analysis-lstm-bert.git
cd sentiment-analysis-lstm-bert
```

### LSTM (pre-trained model included)

```bash
cd lstm
pip install -r requirements.txt
streamlit run app.py        # web app
python predict.py           # or the command line
```

To retrain: `python train.py`

### BERT

The fine-tuned BERT weights are too large for the repo, so train them first (a GPU is strongly recommended):

```bash
cd bert
pip install -r requirements.txt
python train.py             # saves model/bert_sentiment and model/bert_tokenizer
streamlit run app.py
```

## 💡 Example (illustrative output)

```
Enter a review: The plot was predictable but the acting was brilliant.
Predicted Sentiment: Positive (Confidence: 0.87)
```

## 📄 License

[MIT](LICENSE)
