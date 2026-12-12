# Medical intent chatbot

A small medical Q&A bot built for the Innovating AI Solutions hackathon that lablab
MENA ran in August 2023. Your sentence goes in as a bag of words, a three-layer PyTorch
network picks the intent, and the bot answers from that intent's reply list. It runs in
the terminal or on a Streamlit page.

- [Overview](#overview)
- [How it works](#how-it-works)
- [Figure](#figure)
- [A real run](#a-real-run)
- [Install](#install)
- [Run it](#run-it)
- [What the output means](#what-the-output-means)
- [Retraining](#retraining)
- [Limits](#limits)
- [Files](#files)
- [The hackathon](#the-hackathon)
- [Contributing](#contributing)
- [Author](#author)

## Overview

`intents.json` holds 19 tags: three conversational ones (`greeting`, `goodbye`, `thanks`)
and 16 medical ones (`medical_info_1` … `medical_info_16`), each with the patterns that
trigger it and the replies it can give. The bot classifies a sentence into one of those
tags and returns a reply from that tag's list. If the top score is below 0.75 it answers
"I do not understand…" instead of guessing.

It is a closed-domain bot: it answers only inside the 19 tags in `intents.json`. It does
not generate text and it does not look anything up. The medical replies are general
information, not medical advice.

## How it works

1. `nltk_utils.py` tokenises a sentence with `nltk.word_tokenize`, Porter-stems each
   word and builds the bag-of-words vector the model expects.
2. `model.py` is the classifier: `Linear(100, 8) → ReLU → Linear(8, 8) → ReLU →
   Linear(8, 19)`, no softmax at the end (the training loss does that).
3. `train.py` reads `intents.json`, builds 29 training pairs from the 29 patterns,
   trains for 3000 epochs with Adam at learning rate 0.001 and saves the checkpoint to
   `chatbot_qa.pth` together with `input_size`, `hidden_size`, `output_size`,
   `all_words` and `tags`.
4. `chat.py` and `main.py` load that checkpoint, score the sentence, and take the reply
   from whichever tag wins, if its softmax probability clears 0.75.

The vocabulary is the 100 unique stemmed words in `intents.json`, which is why the input
layer is that wide: the model never sees a word that is not in the training patterns.

## Figure

![The bot end to end: sentence, bag of words, three-layer classifier, intent, reply, with the 0.75 confidence gate.](docs/figures/fig-sela.png)

The bot end to end: sentence, bag of words, three-layer classifier, intent, reply, with
the 0.75 confidence gate.

## A real run

[![The bot answering in the Streamlit page](docs/media/demo-poster.png)](docs/media/demo-20s.mp4)

[Watch the 27-second recording](docs/media/demo-20s.mp4). Screen capture of the Streamlit
page with the committed weights, no narration and no editing: five questions taken from
the patterns in `intents.json`, each answered from the intent the classifier picked. The
poster frame above is one of them, "What should I know before starting a new
medication?", answered from the medication intent.

The terminal version, run against the committed `chatbot_qa.pth` with the questions
below typed in order:

```
Let's chat! (type 'quit' to exit)
You: I have a headache
Four: I do not understand...
You: Where do I find treatment?
Four: You can find treatment by doctors or pharmacies
You: How do I get medicine?
Four: Hi there, what can I do for you?
You: Hello
Four: Hello, thanks for visiting
You: quit
```

Two of those answers are worth reading closely, because they show how the gate behaves:
"I have a headache" scores under 0.75 and gets the fallback, while "How do I get medicine?"
scores above 0.75 on the `greeting` tag and gets a greeting instead of the medication
reply. With one training sentence per medical tag, a question phrased away from that
sentence can land on a conversational tag with high confidence. The `Limits` section
below is the honest summary of that.

The [browser demo on Hugging Face](https://huggingface.co/spaces/elsayedelmandoh/medical-intent-chatbot)
runs the same network in the page itself: the exported weights, the Porter stemmer, the bag
of words and the three-layer classifier are plain JavaScript there, with the same 0.75 gate
before it answers. Inference happens in the browser, with no server, no API key and no GPU.
You can also run it locally with the steps below.

![The browser demo answering a medication question: intent medical_info_1, confidence 100%](docs/assets/browser-demo.png)

## Install

Python 3.10 or newer. On a machine without a GPU, take the CPU build of torch:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements.txt` pins the versions this was last run with: torch 2.14.1+cpu, nltk
3.10.4, numpy 2.2.6, streamlit 1.65.0. nltk 3.10 also needs its tokenizer data once:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

The committed `chatbot_qa.pth` is a PyTorch checkpoint, so it is loaded with
`torch.load`; only load it from this repository.

## Run it

```bash
python chat.py            # terminal chat, bot name "Four"; type quit to exit
streamlit run main.py     # the Streamlit page, "Chatbot Service"
```

`train.py` is a separate step and is not needed to chat:

```bash
python train.py           # rewrites chatbot_qa.pth from intents.json
```

## What the output means

- The reply is chosen from the winning tag's `responses` list with `random.choice`, so
  the same question can get a different wording on a different run. The tag it comes
  from is the classifier's decision.
- `I do not understand...` means the top probability was at or below 0.75. It is a
  refusal, not an error.
- The page shows the reply only; it does not show the predicted tag or its probability.
  To see the score, run `chat.py` with a print of `prob`, or read the model output
  directly.

## Retraining

`train.py` seeds nothing: weight initialisation and batch order are random, so a rerun
produces a different `chatbot_qa.pth` and can answer differently. Training the same code
again on the committed `intents.json` moved "How do I get medicine?" from the greeting
reply above to the medication reply, with the same 0.75 gate. The checkpoint in the
repository is the one the recording was made with; if you retrain, expect the wording of
some answers to change and check them again.

Training is also the step that has to be rerun after any change to `intents.json`,
because the tag list and the vocabulary are stored inside the checkpoint.

## Limits

- Closed domain: only the 19 tags in `intents.json` exist. Anything else either lands on
  a nearby tag or gets the fallback.
- Each `medical_info_*` tag has exactly one training sentence, so the model learns 16
  points in a 93-dimensional space. Phrasing that differs from that one sentence is
  likely to fall under 0.75, or to match a conversational tag instead (as in the
  transcript above).
- 29 training pairs in total; the network has 8 hidden units. It is a demo of the
  intent-classification pattern, not a medical model.
- No context: each message is classified alone, so a follow-up question is read as a
  new, unrelated sentence.
- The replies are fixed text from `intents.json`. Nothing is generated, and no medical
  knowledge is stored beyond those strings.
- The vocabulary is English only.

## Files

| file | what it is |
| --- | --- |
| `intents.json` | 19 tags, 29 patterns and their replies |
| `nltk_utils.py` | tokenise, stem, bag of words |
| `model.py` | the three-layer network |
| `train.py` | trains and writes `chatbot_qa.pth` |
| `chatbot_qa.pth` | the trained checkpoint the recording used |
| `chat.py` | terminal chat, bot name "Four" |
| `main.py` | Streamlit page, "Chatbot Service" |
| `requirements.txt` | pinned versions |
| `docs/figures/fig-sela.png` | the end-to-end figure |
| `docs/media/demo-20s.mp4`, `demo-poster.png` | the recording and its poster frame |
| `docs/assets/browser-demo.png` | screenshot of the browser demo |

## The hackathon

Built for Innovating AI Solutions (هاكاثون تعزيز الذكاء الاصطناعي), a 48-hour online
hackathon run by [lablab MENA](https://lablab.ai/) from 10 to 12 August 2023: 1,245
participants, 111 teams, 32 apps submitted. Our team, Technical care, built Sela, a smart
e-health patient-relations site whose bot sorts patient complaints and inquiries and
routes them to the right department. This repository is the medical Q&A bot from that
work: 19 intents, one reply list each, and a 0.75 confidence gate before it answers.

## Contributing

Issues and pull requests are welcome. If you add intents, rerun `train.py` and update the
counts in this README (19 tags, 29 patterns, 100 stemmed words) so they stay true.

## Author

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
