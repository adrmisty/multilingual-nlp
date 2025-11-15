#!/usr/bin/env python3
# coding: utf-8

import torch
from transformers import BertTokenizerFast, BertForTokenClassification, Trainer, TrainingArguments, DataCollatorForTokenClassification
from datasets import Dataset
from sklearn.metrics import classification_report
import numpy as np

# data
SRC_DATASET = "./data/en_gum-ud-train.conllu" # fixed English (took way too long to train)
TGT_DATASET = "./data/pt_pud-ud-test.conllu" # anything from the PUD dir

# !./connlu_to_vectors.py bert-base-multilingual-cased < en_gum-ud-train.conllu > en.mbert
# !./train_mlp.py en.mbert.model < en.mbert
# TODO: train_mlp.py process is 'killed' because loss does not improve after certain epochs
# so it does not yield me any .model file that I can use because Bert library won't allow me to use en.mbert

#SRC_MODEL_NAME = "./en.mbert.model"
SRC_MODEL_NAME = "bert-base-multilingual-cased"
SRC_LANG = "en" ## actually i'm finetuning the English model on Portuguese so it's sorta the src lang too

# !./connlu_to_vectors.py bert-base-multilingual-cased < es_pud-ud-test.conllu > es.mbert
# !./train_mlp.py en.mbert.model < es.mbert
TGT_MODEL_NAME = "pt.mbert"
TGT_LANG = "pt"

# POS tagset (https://universaldependencies.org/es/), Spanish one (similar to PT? i guess)
NUM_LABELS = 17 
LABEL_LIST = ['ADJ', 'ADP', 'ADV', 'AUX', 'CCONJ', 'DET', 'INTJ', 'NOUN', 'NUM', 'PART', 'PRON', 'PROPN', 'PUNCT', 'SCONJ', 'SYM', 'VERB', 'X']
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

POS_LABELS = {"labels" : LABEL_LIST,
              "2id": LABEL2ID,
              "2label": ID2LABEL}

# for model saving
RESULTS = "./results/"

def mbert_crosslingual_pos_tagging():
    # 1. load .conllu files (EN for train, ES for test) into datasets
    print(f"💭 (1) Loading and tokenizing source [{SRC_LANG}] and target [{TGT_LANG}] datasets...")
    tokenizer = BertTokenizerFast.from_pretrained(SRC_MODEL_NAME)
    src_tokenized_data = get_dataset(tokenizer, SRC_DATASET)
    tgt_tokenized_data = get_dataset(tokenizer, TGT_DATASET)

    # 2. training
    print(f"\n💭 (2) Training MBERT model for cross-lingual POS tagging...")
    model = train_mbert(src_tokenized_data, tgt_tokenized_data, tokenizer=tokenizer)

    # 3. prediction
    print(f"\n💭 (3) Predicing tags with MBERT model in target [{TGT_LANG}]...")
    predictions = model.predict(tgt_tokenized_data)

    # 4. evaluation
    print(f"\n💭 (4) Evaluating results...")
    report_mbert(predictions)

### --- datasets


def get_dataset(tokenizer, conllu):
    """Loads a .conllu file into a tokenized HuggingFace dataset."""

    def load(filepath):
        sentences = []
        labels = []
        sentence = []
        label = []
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    if sentence:
                        sentences.append(sentence)
                        labels.append(label)
                        sentence = []
                        label = []
                    continue
                parts = line.strip().split("\t")
                if len(parts) > 3 and "." not in parts[0] and "-" not in parts[0]:
                    sentence.append(parts[1])
                    label.append(parts[3])   
        return sentences, labels

    sentences, tags = load(conllu)
    dataset = Dataset.from_dict({"tokens": sentences, "labels": tags})
    
    # aligned+tokenized dataset
    return dataset.map(lambda x: 
        align(tokenizer, 
              x["tokens"], x["labels"]), 
        batched=True)


### --- tokenizing data

def align(tokenizer, sentences, example_labels, pos_labels = POS_LABELS):
    """Aligns the (tokenized) sentences of a dataset with the UD PoS labels."""

    tokenized_inputs = tokenizer(sentences, 
                                 is_split_into_words=True, padding=True, truncation=True)
    
    # align tokenized labels
    aligned_labels = []
    for i, label in enumerate(example_labels):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(pos_labels["2id"][label[word_idx]])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        aligned_labels.append(label_ids)

    tokenized_inputs["labels"] = aligned_labels
    return tokenized_inputs

### --- mbert

def report_mbert(pred, pos_labels = POS_LABELS): # accuracy eval
    """Evaluates accuracy of cross-lingual POS tagging with Mbert model."""

    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=2)

    true_labels = []
    true_preds = []
    for l_seq, p_seq in zip(labels, preds):
        for l, p in zip(l_seq, p_seq):
            if l != -100:
                true_labels.append(pos_labels["2label"][l])
                true_preds.append(pos_labels["2label"][p])

    report = classification_report(true_labels, true_preds, labels=pos_labels["labels"], zero_division=0)
    print(report)
    return {"accuracy": np.mean(np.array(true_labels) == np.array(true_preds))}

### --- training for crosslingual POS tagging

def train_mbert(train_data, test_data, tokenizer = None, name = SRC_MODEL_NAME, labels = POS_LABELS):
    """Aligns the (tokenized) sentences of a dataset with the UD PoS labels."""

    model = BertForTokenClassification.from_pretrained(
        name,
        num_labels=len(labels["labels"]),
        id2label=labels["2id"],
        label2id=labels["2label"]
    )

    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        learning_rate=2e-5,
        seed=42,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=test_data,
        data_collator=data_collator
    )
    
    trainer.train()
    trainer.save_model(RESULTS)
    
    return trainer



if __name__ == "__main__":
    mbert_crosslingual_pos_tagging()
