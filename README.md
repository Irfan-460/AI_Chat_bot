# AI-Based Chatbot for Answering Farmers' FAQs

A command-line chatbot that answers common farming questions. It uses NLTK for text processing and a small neural network built with TensorFlow/Keras to identify what the user is asking.

## What it can answer

**Crops (15):** Rice, Wheat, Maize, Ragi, Jowar, Pulses, Soyabean, Cotton, Sugarcane, Tobacco, Chillies, Cardamom, Cashew, Coconut, Arecanut

**Topics for each crop (9):** rainfall, soil, irrigation, sowing time, maturity time, seed rate, fertilizer, pesticide, location

It also handles greetings, thanks and requests for help.

## How it works

1. The question is split into words (tokenization).
2. Each word is reduced to its base form (lemmatization).
3. The words are converted into a bag-of-words vector.
4. A feed-forward neural network predicts the intent.
5. A response for that intent is picked from `intent.json`.

**Model:** Input (123) → Dense 128 (ReLU) → Dropout 0.1 → Dense 64 (ReLU) → Dropout 0.1 → Softmax (138 intents)

**Training:** SGD with Nesterov momentum, categorical cross-entropy, 200 epochs, batch size 5

**Dataset:** 138 intents and 704 example questions

**Result:** about 97% training accuracy, as stated in the project report. There is no separate test set, so this does not measure performance on new questions.

## Project structure

| File | Purpose |
|---|---|
| `intent.json` | Intents, example questions and responses |
| `training.py` | Prepares the data and trains the model |
| `chatbot.py` | Runs the chatbot in the terminal |
| `words.pkl` | Saved vocabulary |
| `classes.pkl` | Saved intent labels |
| `chatbotmodel.h5` | Trained model |

## Setup

The code uses older Keras and NumPy behaviour, so use Python 3.8–3.10 with these versions:

```bash
pip install "tensorflow==2.10.*" "numpy<1.24" nltk
python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'wordnet', 'omw-1.4')]"
```

## Usage

Run these from the project folder:

```bash
python chatbot.py     # start the chatbot (uses the saved model)
python training.py    # optional: retrain after editing intent.json
```

Press `Ctrl+C` to exit.

## Limitations

- Command-line only, English only.
- Matching is case-sensitive, and the training script handles capital letters inconsistently, so wording can affect the answer.
- The program stops with an error if no intent scores above the 0.25 threshold.
- Answers are fixed text from the dataset. Confirm farming decisions with a local agricultural expert.

## Future work

- A simple user interface
- Regional language support
- More training data and a proper test set
- Hosting on a server

## Credits

The project report for this chatbot (May 2022, Motilal Nehru National Institute of Technology Allahabad) is by Jayant Gaur, Mopuri Saicharan Reddy, Harsh Kumar and Mohit Kemkuriya, supervised by Dr. Sarsij Tripathi.
