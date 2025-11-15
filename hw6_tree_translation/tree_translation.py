#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import subprocess
import os
import shutil
from collections import defaultdict, Counter
import numpy as np


# spanish-portuguese (i already had downloaded all parallel data + fasttext embeddings for them)
SRC_CODE = "es"
TGT_CODE = "pt"

# parallel data
SRC_TEXT = "./data/Europarl.es-pt.es"
TGT_TEXT = "./data/Europarl.es-pt.pt"
SRC_TREEBANK = "./data/es_gsd-ud-train.conllu"
TGT_TREEBANK = "./data/pt_gsd-ud-test.conllu"

# fast alignment + embeddings
UDPIPE_BIN = "udpipe"
FASTALIGN_BIN = "./fast_align/build/fast_align"
SRC_EMBED = "./data/cc.es.300.vec" 

# udpipe
SRC_UDPIPE = "./models/spanish-gsd-ud-2.5-191206.udpipe"
TGT_UDPIPE = "./models/portuguese-gsd-ud-2.5-191206.udpipe"
FAST_BIN = "/mnt/c/Users/adria/Desktop/ÚFAL/Summer \'25/NPFL120 - Multilingual NLP/npfl120/fast_align/build/fast_align"

RESULTS_DIR = "./results"
PROJECTED_FILE = RESULTS_DIR + "/projected_pos.es-pt"
FASTALIGN_FILE = RESULTS_DIR + "/fast_aligned.es-pt"
TRANSLATED_PARSER = RESULTS_DIR + "/translated.parser.udpipe"
TRANSLATED_PARSING = RESULTS_DIR + "/es-pt.translated.parsed.conllu"
os.makedirs(RESULTS_DIR, exist_ok=True)

TRANSLATED_TREEBANK = f"{RESULTS_DIR}/translated_treebank.{TGT_CODE}.conllu"

# ------------------------------------------

def translate_treebank_pos_tagging():
    
    ## --------- POS PROJECTION hw4 logic start
    # 1. tag both treebanks for source and target
    #project_pos()
    ## --------- HW4 logic end

    # 4. treebank translation
    print("🌍 (5.1) Translating treebank (embeddings load)...")
    lexicon = get_lexicon(PROJECTED_POS_FILE)
    embeddings = load_embed(SRC_EMBED, SRC_TREEBANK)
    print("🌍 (5.2) Carrying out translation...")
    translate(SRC_TREEBANK, lexicon, embeddings, TRANSLATED_TREEBANK)

    # 5. train parser from translated treebank
    print(f" \n💭 (6) Training and running parser with translated treebank...")
    train_parser(TGT_UDPIPE, TRANSLATED_TREEBANK, TRANSLATED_PARSER)
    
    # 6. run that parser on target data
    run_parser(TRANSLATED_PARSER, TGT_TREEBANK, TRANSLATED_PARSING)
    
    # 7. evaluate against the gold standard 
    print(f" \n💭 (7) Evaluating UAS/LAS scores...")
    evaluate(TRANSLATED_PARSING, TGT_TREEBANK)
    
# -------------------------------------------------------
# treebank translation logic!
    
def translate(src_conllu, lexicon, embeddings, translated_conllu):
    """Translates a treebank by translating each word form,
    and matching it to the closest word in the embeddings for the source."""
    
    with open(src_conllu, encoding="utf-8") as src_f, open(translated_conllu, "w", encoding="utf-8") as out_f:
        for line in src_f:
            if line.startswith("#") or not line.strip():
                out_f.write(line)
                continue
            parts = line.strip().split("\t")
            if len(parts) != 10:
                out_f.write(line)
                continue
            
            ## >>> translate each word form in the source treebank (second column) 
            # by its most frequent target counterpart from the parallel data
            form, upos = parts[1].lower(), parts[3]
            translated = lexicon.get((form, upos), lexicon.get((form,), None))
            
            # use embeddings to gather closest possible translation
            if translated is None and form in embeddings:
                translated = match(form, embeddings)
                
            elif translated is None:
                translated = form
            parts[1] = translated
            out_f.write("\t".join(parts) + "\n")
        
    print(f"✅ Translated treebank saved: {translated_conllu}")


# ---------------------------------- parsing logic


def train_parser(model_path, train_file, out_model, max_sentences=20):
    """Train a UDPipe parser (no tokenizer, no tagger)."""

    train_sample = train_file.replace(".conllu", f"_{max_sentences}.conllu")
    def sample(input_conllu, output_conllu, max_sentences):
        """
        Gets a random sample of a given number of sentences from a treebank
        (in order not to use the full one in training, too big).
        """
        import random
        
        with open(input_conllu, 'r', encoding='utf-8') as f:
            content = f.read()

        sentences = content.strip().split('\n\n')
        if max_sentences and len(sentences) > max_sentences:
            sentences = random.sample(sentences, max_sentences)

        with open(output_conllu, 'w', encoding='utf-8') as f_out:
            f_out.write('\n\n'.join(sentences) + '\n')

    print(f"⚙️ Training parser from a sample of {max_sentences} from the treebank at {train_file}...")
    sample(train_file, train_sample, max_sentences)
    
    command = (
        f"{UDPIPE_BIN} --train {model_path} --tokenizer=none --tagger=none < {train_sample}"
    )
    subprocess.run(command, shell=True, check=True)
    print(f"✅ UDPipe parser trained from translated treebank, saved to {out_model}")


def run_parser(model_file, gold_file, output_file):
    # parse the target treebank
    command = (
        f"{UDPIPE_BIN} --parse "
        f"--input=conllu --output=conllu "
        f"{model_file} {gold_file} > {output_file}"
    )
    subprocess.run(command, shell=True, check=True)
    print(f"✅ Target treebank parsed and saved to {output_file}!")


def evaluate(pred_file, gold_file):
    """
    Evaluate LAS and UAS between two parsed CONLLU files.
    (pred_file is the one by my translated treebank, gold file is the original).
    """
    correct_las, correct_uas, total = 0, 0, 0

    def parse_sentences(filename):
        with open(filename, encoding='utf-8') as f:
            sentence = []
            for line in f:
                line = line.strip()
                if line == "":
                    if sentence:
                        yield sentence
                        sentence = []
                elif not line.startswith("#"):
                    parts = line.split("\t")
                    if len(parts) >= 8 and "-" not in parts[0] and "." not in parts[0]:
                        sentence.append((parts[0], parts[6], parts[7]))  
            if sentence:
                yield sentence

    # compare predictions vs gold standard
    pred_sents = list(parse_sentences(pred_file))
    gold_sents = list(parse_sentences(gold_file))

    for pred, gold in zip(pred_sents, gold_sents):
        for (pid, phead, prel), (gid, ghead, grel) in zip(pred, gold):
            if pid != gid:
                continue
            total += 1
            if phead == ghead:
                correct_uas += 1
                if prel == grel:
                    correct_las += 1

    uas = correct_uas / total * 100 if total > 0 else 0.0
    las = correct_las / total * 100 if total > 0 else 0.0

    print(f"> UAS: {uas:.2f}%, LAS: {las:.2f}% ({correct_las}/{total})")
    return uas, las


def match(tgt_word, src_embeddings):
    """Gets the closest word to an input one in some word embedding vectors."""
    
    word = tgt_word
    
    # case: not in the embeddings
    if word not in src_embeddings:
        return word
    
    # otherwise, get similarity with vectors in embeddings
    vec = src_embeddings[word]
    best_word = word
    best_sim = -1
    for w, v in src_embeddings.items():
        # word similarity
        sim = np.dot(vec, v) / (np.linalg.norm(vec) * np.linalg.norm(v))
        if sim > best_sim and w != word:
            best_word = w
            best_sim = sim
    
    # most similar, closest word
    return best_word

def get_lexicon(projected_file):
    """Gets a lexicon of the words and correspondent assigned tags
    in a .conllu file (especifically the POS-projected one cross-lingually)."""
    
    lexicon = {}
    with open(projected_file, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            _, word, tag = parts
            word = word.lower()
            lexicon[(word, tag)] = word
            lexicon[(word, )] = word
    return lexicon


def load_embed(embedding_path, treebank):
    print(f"📦 Loading only necessary FastText embeddings in [{SRC_CODE}]...")

    needed_words = {line.split("\t")[1].lower() for line in open(treebank, encoding="utf-8") if not line.startswith("#") and "\t" in line}
    print(f"\t> Needed embedding words: {len(needed_words)}")
    
    vectors = {}
    needed_words = set(needed_words)
    with open(embedding_path, encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if word in needed_words:
                vec = np.array(list(map(float, parts[1:])))
                vectors[word] = vec
    return vectors



# -------------------------------------------------------
# POS_TAGGING logic from hw4! (using FastAlign for alignments)

SRC_TAGGED = f"{RESULTS_DIR}/tagged.{SRC_CODE}.conllu"
TGT_TAGGED = f"{RESULTS_DIR}/tagged.{TGT_CODE}.conllu"
PARALLEL_FILE = f"{RESULTS_DIR}/parallel.{SRC_CODE}-{TGT_CODE}"
ALIGN_FILE = f"{RESULTS_DIR}/aligned.{SRC_CODE}-{TGT_CODE}"
PROJECTED_POS_FILE = f"{RESULTS_DIR}/projected_{SRC_CODE}-{TGT_CODE}.conllu"


def project_pos():
    print(f"💭 (1) Tagging and tokenizing source [{SRC_CODE}] and target [{TGT_CODE}] files...")
    tag_and_tokenize(SRC_TEXT, SRC_UDPIPE, SRC_TAGGED)
    tag_and_tokenize(TGT_TEXT, TGT_UDPIPE, TGT_TAGGED)

    # 2. fast align
    print(f"\n💭 (2) Aligning tokens with Fast Align...")
    fast_align()

    # 3. pos projection
    print("\n💭 (4) Inferring POS tags from source to target language with Fast Align...")
    project_POS()


def tag_and_tokenize(input_path, model_path, output_path, limit=100000, num_batch=1, batch_size=50000):
    """
    Tokenizes and tags a file in a given language with its respective UDPIPE trained tagger.
    If the file is too big (more lines than a given threshold), it is processed in batches.
    Moreover the option is given to choose the number of batches. 
    """
    
    def batch_tag_and_tokenize(input_path, model_path, output_path, num_batch, batch_size):
        """ Helper function for tag+tokenize.
        Tags large input files in smaller batches using UDPipe.
        """
        temp_dir = "temp_batches"
        os.makedirs(temp_dir, exist_ok=True)

        try:
            with open(input_path, "r", encoding="utf-8") as infile:
                for batch_n in range(1, num_batch+1):
                    lines = [infile.readline() for _ in range(batch_size)]
                    lines = [line for line in lines if line.strip()]
                    
                    if not lines:
                        break  
                    
                    batch_file = os.path.join(temp_dir, f"batch_{batch_n}.txt")
                    output_batch = os.path.join(temp_dir, f"batch_{batch_n}.conllu")

                    with open(batch_file, "w", encoding="utf-8") as chunk_f:
                        chunk_f.writelines(lines)

                    command = f"{UDPIPE_BIN} -tokenize --tag {model_path} < {batch_file} > {output_batch}"
                    subprocess.run(command, shell=True, check=True)

                    # write batch subprocess results to output alignment file
                    with open(output_path, "w", encoding="utf-8") as outfile:
                        batch_file = os.path.join(temp_dir, f"batch_{batch_n}.conllu")
                        with open(batch_file, "r", encoding="utf-8") as infile:
                            outfile.write(infile.read())

                    print(f"\t(..) File batch {batch_n} processed and {output_path} updated.")

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"✅ File batch processing complete!")

    with open(input_path, 'r', encoding='utf-8') as f_src:
        SENT = [line.strip() for line in f_src.readlines()][0:batch_size]

    num_lines = sum(1 for _ in open(input_path, encoding="utf-8"))
    print(f"\n    >📏 {input_path} file contains {num_lines} lines.")

    if num_lines <= limit:
        print(f"\n🟢 Tagging file with UdPipe ({num_lines} lines)...")
        command = f"{UDPIPE_BIN} --tokenize --tag {model_path} < {input_path} > {output_path}"
        result = subprocess.run(command, shell=True, check=True)

        #  for debugging
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
    else:
        #print(f"\n🟡 Tagging file with UdPipe using batched processing (file too large)...")
        #print(f"📛 Only tagging a sample of (n={num_batch}) batches...")
        print(f"\n🟡 Tagging file with UdPipe ({num_batch} batches with {batch_size} lines each)...")
        batch_tag_and_tokenize(input_path, model_path, output_path, num_batch, batch_size)
    
    print(f"✅ UdPipe tagging complete! Tagged file saved to {output_path}.")

    return SENT

def get_token_lines(path):
    lines = []
    tokens = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                if tokens:
                    lines.append(tokens)
                    tokens = []
                continue

            parts = line.strip().split("\t")
            if "-" in parts[0] or "." in parts[0]:  # skip multiword tokens and empty nodes
                continue

            tokens.append(parts[1])

    if tokens:
        lines.append(tokens)

    return lines

def get_fastalign_input_sentences():
    """
    Creates a FastAlign-compatible aligned file from source and target tokenized files.
    Input to fast_align must be tokenized and aligned into parallel sentences. 
    Each line is a source language sentence and its target language translation,
    separated by a triple pipe symbol with leading and trailing white space (|||).:
    """
    src_lines = get_token_lines(SRC_TAGGED)
    tgt_lines = get_token_lines(TGT_TAGGED)

    with open(PARALLEL_FILE, "w", encoding="utf-8") as out:
        for src, tgt in zip(src_lines, tgt_lines):
            # fix for python-style token data for fast_align input
            out.write(f"{' '.join(src)} ||| {' '.join(tgt)}\n")
            
    print(f"✅ Parallel |||-separated sentences for input to Fast Align saved to {PARALLEL_FILE}!")
    
def fast_align():
    """
    Runs fast align on a {source - target} token-parallel input file.
    """    
    try:      
        print(f"⚡ Parallelizing source and target sentences...")  
        get_fastalign_input_sentences()
        
        print(f"⚡ Running FastAlign on parallel source-target sentences...")  
        command = f"wsl \"{FAST_BIN}\" -i {PARALLEL_FILE}  -d -o -v > {FASTALIGN_FILE}"
        subprocess.run(command, shell=True, check=True)
        
        print(f"✅ FastAlign completed! Output saved to {FASTALIGN_FILE}.")
    
    except subprocess.CalledProcessError as e:
        print(f"⚠️ Error while running FastAlign: {e}")
        print(f"Command: {' '.join(command)}")
        
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

def get_source_POS():
    """
    Loads UD POS tags from a source-language tagged file
    (as given by its respective trained UdPipe tagger).
    """
    pos_tags = []
    current_sent = []
    path = SRC_TAGGED
    
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            if not line:
                if current_sent:
                    pos_tags.append(current_sent)
                    current_sent = []
                continue

            if line.startswith("#"):
                continue

            # Ignore multiword token lines (like 2-3)
            if "-" in line.split("\t")[0]:
                continue

            fields = line.split("\t")
            if len(fields) >= 4:
                current_sent.append(fields[3])
    
    if current_sent:
        pos_tags.append(current_sent)

    return pos_tags


def project_POS():
    """
    Projects UD POS tags from the tags of the source language
    with which the target language is word-aligned in the given file,
    and based on the respective source and target sentences.
    This projection is done based on intersection for 1:1 mappings
    and majority voting.
    """
    # source PoS + target taggedsentences
    src_POS = get_source_POS()
    target_SENT = get_token_lines(TGT_TAGGED)
    POS = defaultdict(list)
    
    with open(FASTALIGN_FILE, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            alignments = line.strip().split()
            
            tags = src_POS[idx]
            tgt_words = target_SENT[idx]
            
            for pair in alignments:
                src_index, tgt_index = map(int, pair.split('-'))
                if src_index < len(tags) and tgt_index < len(tgt_words):
                    tgt_key = (idx, tgt_index)
                    if tgt_key not in POS:
                        POS[tgt_key] = []
                    POS[tgt_key].append((tags[src_index], tgt_words[tgt_index]))  

    voted_POS = {}
    for key, taglist in POS.items():
        best = Counter([tag for tag, word in taglist]).most_common(1)[0][0]
        voted_POS[key] = best

    projected_POS = {}
    for key, taglist in POS.items():
        word = taglist[0][1] 
        projected_POS[key] = (word, voted_POS[key])

    with open(PROJECTED_FILE, "w", encoding="utf-8") as f:
        for key, (word, tag) in projected_POS.items():
            f.write(f"{key[0]},{key[1]}\t{word}\t{tag}\n")

    print(f"✅ Projected POS tags saved to {PROJECTED_FILE}.")

    return projected_POS


if __name__ == "__main__":
    translate_treebank_pos_tagging()
