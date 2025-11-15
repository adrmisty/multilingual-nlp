#!/usr/bin/env python3
#coding: utf-8

import subprocess

# bilingual dictionary
DICT = "./data/dic/en-es_dict.txt"
DIC_PATH = "./data/dic/en-es_vecmap.dic"

# source language (EN)
SRC_CODE = "en"
SRC_TREE = "./data/treeb/samples/en_gum-ud-train-10.conllu"
SRC_EMBED = "./data/fasttext/cc.en.300.vec"
SRC_MAP = "./results/map/mapped.en.vec"

# target language (ES)
TGT_CODE = "es"
TGT_TREE = "./data/treeb/samples/es_gsd-ud-test-10.conllu"
TGT_TREE_FULL = "./data/treeb/es_gsd-ud-test.conllu"
TGT_EMBED = "./data/fasttext/cc.es.300.vec"
TGT_MAP = "./results/map/mapped.es.vec"


# udpipe models
EMBED_MODEL = "./results/bilingual_parser.udpipe"
UDPIPE_BIN = "udpipe.exe"

# output
RESULTS_DIR = "./results"
MERGED_FILE = "./results/en-es_bilingual.vec"
PARSED_FILE = "./results/parsed.conllu"


def bilingual_embed(src_code, tgt_code):

    # 1. prepare the dictionary
    #DIC_PATH = get_dictionary(DICT)

    # 2. maps embeddings
    print(f"\n\n\n💭 1. Running Vecmap...")
    # test on first 10 sentences
    #SRC_MAPPED, TGT_MAPPED = map_embeddings(SRC_EMBED, src_code, TGT_EMBED, tgt_code, dictionary=DIC_PATH)
    
    # 3. merges them
    print(f"\n\n\n💭 2. Merging the mapped embeddings...")
    #MERGED_FILE = merge_embeddings(SRC_MAP, TGT_MAP)
    
    # 4. train UDPipe parser
    print(f"\n\n\n💭 3. Training UDPipe parser with bilingual embeddings...")
    #train_parser(MERGED_FILE, SRC_TREE, EMBED_MODEL)

    # 5. evaluate the model
    print(f"\n\n\n💭 4. Evaluating parser...")
    run_parser(EMBED_MODEL, TGT_TREE_FULL, PARSED_FILE)
    evaluate_parser(EMBED_MODEL, TGT_TREE_FULL, PARSED_FILE)


def map_embeddings(src_embed, src_code, tgt_embed, tgt_code, dictionary=None):
    """Maps embeddings from a source language to a target language.
    """
    
    # 0. trim embeddings
    
    # head -n 100001 cc.en.300.vec > cc.en.300.trimmed.vec
    # head -n 100001 cc.de.300.vec > cc.de.300.trimmed.vec
    trimmed_src = src_embed.replace('vec', 'trimmed.vec')
    trimmed_tgt = tgt_embed.replace('vec', 'trimmed.vec')
    # keep the header
    """
    print(f"\t⚙️ Trimming large embeddings (to 100k lines)...")
    command = f"head -n 100001 {src_embed} > {trimmed_src}"
    subprocess.run(command, shell=True, check=True)
    command = f"head -n 100001 {tgt_embed} > {trimmed_tgt}"
    subprocess.run(command, shell=True, check=True)
    """
    
    mapped_src = f"./results/map/mapped.{src_code}.vec"
    mapped_tgt = f"./results/map/mapped.{tgt_code}.vec"

    print(f"\t⚙️ Mapping embeddings... mode: [{'supervised' if dictionary else 'unsupervised'}]")
    if dictionary: # if supervised = True
        command = f"python3 ./vecmap/map_embeddings.py --batch_size 64 --supervised {dictionary} {trimmed_src} {trimmed_tgt} {mapped_src} {mapped_tgt}"
    else:
        command = f"python3 ./vecmap/map_embeddings.py --unsupervised {trimmed_src} {trimmed_tgt} {mapped_src} {mapped_tgt}"
    
    subprocess.run(command, shell=True, check=True)
    print(f"✅ Mapped embeddings successfully from [{src_code}] to [{tgt_code}]!")
    
    return mapped_src, mapped_tgt


def merge_embeddings(src_mapped, tgt_mapped):
    """Merges the mapped source and target embeddings into one file."""
    embeddings = {}
    
    with open(src_mapped, 'r', encoding='utf-8') as f:
        next(f)  # skip header
        for line in f:
            word, *vec = line.strip().split()
            embeddings[word] = vec
            
    with open(tgt_mapped, 'r', encoding='utf-8') as f:
        next(f)
        for line in f:
            word, *vec = line.strip().split()
            if word not in embeddings:
                embeddings[word] = vec
                
    print("f\t⚙️ Saving merged embeddings...")
    output_file = MERGED_FILE
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"{len(embeddings)} {len(vec)}\n")
        for word, vec in embeddings.items():
            f.write(f"{word} {' '.join(vec)}\n")
    print(f"✅ Merged embeddings saved to {output_file}!")

    return output_file


def get_dictionary(input_file):
    """Processes downloaded dictionary into format accepted by Vecmap (word-translation space-separated pairs)."""
    output_file = './data/dic/es-en_vecmap.dic' # <-- output file for VecMap
    
    with open(input_file, 'r', encoding='utf-8') as fin, open(output_file, 'w', encoding='utf-8') as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            
            # source - target - domain
            parts = line.split('\t')
            if len(parts) != 2:
                continue  # skip bad lines
        
            en_part, es_part = parts[0], parts[1]
            
            # extra spaces
            en_words = [w.strip() for w in en_part.split(';')]
            es_words = [w.strip() for w in es_part.split(';')]
            
            # every English word with every Spanish word
            for en_word in en_words:
                for es_word in es_words:
                    # skip multiword entries
                    if " " in en_word or " " in es_word:
                        continue
                    fout.write(f"{en_word} {es_word}\n")
                    
    return output_file

def train_parser(embeddings_file, src_train, model_path):
    """Trains a UDPipe parser using the bilingual embeddings."""
    command = (
        f"{UDPIPE_BIN} --train {model_path} "
        f"--tokenizer=none --tagger=none --parser=embedding_form_file={embeddings_file} "
        f"{src_train}"
    )
    
    subprocess.run(command, shell=True, check=True)
    print(f"✅ UDPipe parser trained and saved to {model_path}")

def run_parser(model_file, gold_file, output_file):
    # parse the target treebank
    parse_command = (
        f"{UDPIPE_BIN} --parse "
        f"--input=conllu --output=conllu "
        f"{model_file} {gold_file} > {output_file}"
    )
    subprocess.run(parse_command, shell=True, check=True)
    print(f"✅ Target treebank parsed and saved to {output_file}")


def evaluate_parser(model_file, gold_file, output_file):
    """Evaluates the parser."""

    total = 0
    correct_pos = 0
    correct_heads = 0
    correct_deprel = 0

    with open(gold_file, 'r', encoding='utf-8') as f_gold, open(output_file, 'r', encoding='utf-8') as f_pred:
        gold_lines = f_gold.readlines()
        pred_lines = f_pred.readlines()

    for gold_line, pred_line in zip(gold_lines, pred_lines):
        if gold_line.startswith("#") or not gold_line.strip():
            continue

        gold_parts = gold_line.strip().split("\t")
        pred_parts = pred_line.strip().split("\t")

        if len(gold_parts) != 10 or len(pred_parts) != 10 or not gold_parts[0].isdigit():
            continue

        gold_pos = gold_parts[3]
        gold_head = gold_parts[6]
        gold_deprel = gold_parts[7]

        pred_pos = pred_parts[3]
        pred_head = pred_parts[6]
        pred_deprel = pred_parts[7]

        total += 1
        if gold_pos == pred_pos:
            correct_pos += 1
        if gold_head == pred_head:
            correct_heads += 1
        if gold_deprel == pred_deprel:
            correct_deprel += 1

    pos_acc = correct_pos / total * 100 if total > 0 else 0.0
    head_acc = correct_heads / total * 100 if total > 0 else 0.0
    deprel_acc = correct_deprel / total * 100 if total > 0 else 0.0

    print(f"✅ Evaluation finished:")
    print(f"  POS Accuracy:     {pos_acc:.2f}%")
    print(f"  Head Accuracy:    {head_acc:.2f}%")
    print(f"  Deprel Accuracy:  {deprel_acc:.2f}%")
    print(f"  Total tokens:     {total}")


    # TODO-question: WHY DOES THIS NOT PRINT ANYTHING???
    eval_command = f"{UDPIPE_BIN} --accuracy {model_file} {gold_file} {output_file}"
    
    try:
        result = subprocess.run(eval_command, shell=True, check=True, capture_output=True, text=True)
        print(result.stdout) 
    except subprocess.CalledProcessError as e:
        print(f"Error during UDPipe evaluation: {e}")
        print(f"Error output: {e.stderr}")
    


if __name__ == "__main__":
    bilingual_embed(SRC_CODE, TGT_CODE)
