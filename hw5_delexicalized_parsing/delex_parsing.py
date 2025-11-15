#!/usr/bin/env python3
#coding: utf-8

import subprocess
import os
import shutil
from collections import defaultdict, Counter

# trained UDPIPE source language model (ES), and source parallel .txt file
SRC_UDPIPE = "./udpipe_taggers/spanish-gsd-ud-2.5-191206.udpipe"  
SRC_TEXT = "./data/Europarl.es-pt.es"
SRC_TREE = "./data/UD_Spanish-GSD/es_gsd-ud-train.conllu"
SRC_TREE_SHORT = "./data/samples/es_gsd-ud-train-100.conllu" # TODO: TRY WITH DIFFERENT SAMPLES

# trained UDPIPE source language model (PT), and target parallel .txt file
TGT_UDPIPE = "./udpipe_taggers/portuguese-gsd-ud-2.5-191206.udpipe"
TGT_TEXT = "./data/Europarl.es-pt.pt"
TGT_GOLD = "./data/pt_gsd-ud-test.conllu"
# aligner
UDPIPE_BIN = "udpipe.exe"
FAST_BIN = "/mnt/c/Users/adria/Desktop/ÚFAL/Summer \'25/NPFL120 - Multilingual NLP/npfl120/fast_align/build/fast_align"
ATOOLS_BIN = "/mnt/c/Users/adria/Desktop/ÚFAL/Summer \'25/NPFL120 - Multilingual NLP/npfl120/fast_align/build/atools"

# output
RESULTS_DIR = "./results"

def parse_crosslingually(src_code, tgt_code):
    # 0. file names
    paths_parse = setup_PARSE(src_code, tgt_code)

    # 1. project POS from Spanish to Portuguese
    #paths_pos = setup_POS(src_code, tgt_code)
    paths_pos = project_crosslingually(src_code, tgt_code)

    # 2. train parser in Spanish
    print(f"\n\n\n💭 (PAR.1) Training delexicalized parser in [{src_code}]...")
    # test on first 100 sentences
    train_parser(SRC_TREE_SHORT, paths_parse["PARSER_MODEL"], delexicalized=True)
    
    # 3. parse Portuguese with Spanish delex. parser
    print(f"\n💭 (PAR.2) Parsing [{tgt_code}] file with [{src_code}] parser...")
    run_parser(paths_parse["PARSER_MODEL"], paths_pos["PROJECTED_FILE"], paths_parse["PARSED_FILE"])
    
    # 4. evaluation
    print(f" \n💭 (4) Evaluating accuracy (UAS/LAS)...")
    evaluate_parser(paths_parse["PARSED_FILE"], TGT_GOLD)

def project_crosslingually(src_code, tgt_code):
    # 0. file names
    paths = setup_POS(src_code, tgt_code)

    # 1. tag both files with their respective trained taggers
    print(f"💭 (POS.1) Tagging source [{src_code}] and target [{tgt_code}] files...")
    #tag_and_tokenize(SRC_TEXT, SRC_UDPIPE, paths["SRC_TAGGED"])
    #tag_and_tokenize(TGT_TEXT, TGT_UDPIPE, paths["TGT_TAGGED"])

    # 2. fast align
    print(f"\n💭 (POS.2) FastAligning...")
    #run_fast_align(paths)

    # 3. POS inference    
    print("\n💭 (POS.3) Projecting...")
    target_POS = project(paths)

    # 4. evaluation of accuracy
    print(f" \n💭 (POS.4) Evaluating...")
    accuracy = evaluate_POS(target_POS, paths["TGT_TAGGED"])
    print(f"> Accuracy [{src_code}-{tgt_code}]: {accuracy:.2f}%")
    
    return paths


# ------------------------------------------------------------------------------------------ DELEX PARSING HOMEWORK


def setup_PARSE(src_code, tgt_code):
    """Helper function to set file names for the specific languagees to work with."""
    results_dir = "./results"
    os.makedirs(results_dir, exist_ok=True)  # Ensure results directory exists
    return {
        "SRC_TAGGED": f"{results_dir}/tagged.{src_code}.conllu",
        "TGT_TAGGED": f"{results_dir}/tagged.{tgt_code}.conllu",
        "PARSED_FILE": f"{results_dir}/{src_code}-{tgt_code}.delex.parser.udpipe",
        "PARSER_MODEL": f"{results_dir}/{src_code}-{tgt_code}.parsed.conllu"
    }

def train_parser(input_path, output_model_path, delexicalized=True):
    """
    Trains a UDPipe parser on the given conllu training file.
    """
    
    # cat cs-ud-train.conllu | 
    # ./udpipe --train --parser='embedding_form=0;embedding_feats=0;' --tokenizer=none --tagger=none cs.delex.parser.udpipe

    parser_args = "embedding_feats=0;"
    if delexicalized: # if delexicalized=True, disables word form embeddings and morphological features
        parser_args = "embedding_form=0;" + parser_args

    print(f"⚙️ Training UDPipe parser: {'delexicalized' if delexicalized else 'lexicalized'}...")
    command = f"{UDPIPE_BIN} --train --parser='{parser_args}' --tokenizer=none --tagger=none {output_model_path} < {input_path}"
    subprocess.run(command, shell=True, check=True)
    print(f"✅ Parser trained and saved to {output_model_path}.")

def run_parser(model_path, input_path, output_path):
    """
    Applies a trained UDPipe parser model to the input file (only parses, doesn't tag or tokenize).
    Parses only (no tagging/tokenizing).
    """
    
    # udpipe --parse --accuracy path/to/model < test.conllu
    
    command = f"{UDPIPE_BIN} --parse --accuracy {model_path} < {input_path} > {output_path}"
    print(f"🔍 Parsing with UDPipe model {model_path}...")
    subprocess.run(command, shell=True, check=True)
    print(f"✅ Parsed output saved to {output_path}.")

def evaluate_parser(parsed_path, gold_path):
    """
    Compares a parsed .conllu file to a gold .conllu file, and reports UAS and LAS scores.
    """
    total = 0
    correct_uas = 0
    correct_las = 0

    with open(parsed_path, 'r', encoding='utf-8') as parsed_f, \
         open(gold_path, 'r', encoding='utf-8') as gold_f:

        parsed_lines = parsed_f.readlines()
        gold_lines = gold_f.readlines()

        for pline, gline in zip(parsed_lines, gold_lines):
            if pline.startswith("#") or gline.startswith("#") or not pline.strip():
                continue

            parsed_parts = pline.strip().split("\t")
            gold_parts = gline.strip().split("\t")

            if '-' in parsed_parts[0] or '.' in parsed_parts[0]:
                continue
            if len(parsed_parts) < 8 or len(gold_parts) < 8:
                continue

            parsed_head = parsed_parts[6]
            parsed_deprel = parsed_parts[7]
            gold_head = gold_parts[6]
            gold_deprel = gold_parts[7]

            total += 1
            if parsed_head == gold_head:
                correct_uas += 1
                if parsed_deprel == gold_deprel:
                    correct_las += 1

    uas = (correct_uas / total * 100) if total else 0.0
    las = (correct_las / total * 100) if total else 0.0

    print(f"📊 UAS: {uas:.2f}%, LAS: {las:.2f}% ({correct_las}/{total})")
    return uas, las


# ------------------------------------------------------------------------------------------ POS TAGGING HOMEWORK

def tag_and_tokenize(input_path, model_path, output_path, num_batch=1, batch_size=50000, limit=100000):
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

def fast_align_format(paths):
    """
    Creates a FastAlign-compatible aligned file from source and target tokenized files.
    Input to fast_align must be tokenized and aligned into parallel sentences. 
    Each line is a source language sentence and its target language translation,
    separated by a triple pipe symbol with leading and trailing white space (|||).:
    """
    src_lines = get_token_lines(paths["SRC_TAGGED"])
    tgt_lines = get_token_lines(paths["TGT_TAGGED"])

    with open(paths["PARALLEL_FILE"], "w", encoding="utf-8") as out:
        for es, el in zip(src_lines, tgt_lines):
            # fix for python-style token data for fast_align input
            out.write(f"{' '.join(es)} ||| {' '.join(el)}\n")
            
    print(f"✅ Parallel |||-separated sentences for input to Fast Align saved to {paths['PARALLEL_FILE']}!")
    
def run_fast_align(paths):
    """
    Runs fast align on a {source - target} token-parallel input file.
    """    
    try:      
        print(f"⚡ Parallelizing source and target sentences...")  
        fast_align_format(paths)
        
        print(f"⚡ Running FastAlign on parallel source-target sentences...")  
        command = f"wsl \"{FAST_BIN}\" -i {paths['PARALLEL_FILE']}  -d -o -v > {paths['FASTALIGN_FILE']}"
        subprocess.run(command, shell=True, check=True)
        
        print(f"✅ FastAlign completed! Output saved to {paths['FASTALIGN_FILE']}.")
    
    except subprocess.CalledProcessError as e:
        print(f"⚠️ Error while running FastAlign: {e}")
        print(f"Command: {' '.join(command)}")
        
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

def get_source_POS(paths):
    """
    Loads UD POS tags from a source-language tagged file
    (as given by its respective trained UdPipe tagger).
    """
    pos_tags = []
    current_sent = []
    path = paths["SRC_TAGGED"]
    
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

def project(paths):
    """
    Projects UD POS tags from the tags of the source language
    with which the target language is word-aligned in the given file,
    and based on the respective source and target sentences.
    This projection is done based on intersection for 1:1 mappings
    and majority voting.
    """
    src_POS = get_source_POS(paths)
    target_SENT = get_token_lines(paths["TGT_TAGGED"])
    POS = defaultdict(list)
    #PUNCT_TAGS = {"PUNCT", "SYM"}

    with open(paths["FASTALIGN_FILE"], 'r', encoding='utf-8') as f:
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

    with open(paths["PROJECTED_FILE"], "w", encoding="utf-8") as f:
        num_sentences = len(target_SENT)
        for sent_id in range(num_sentences):
            f.write(f"# sent_id = {sent_id+1}\n")
            words = target_SENT[sent_id]
            for idx, word in enumerate(words):
                key = (sent_id, idx)
                form = word
                upos = projected_POS[key][1] if key in projected_POS else "X"
                head = 0 if idx == 0 else 1
                deprel = "root" if idx == 0 else "dep"
                f.write(f"{idx+1}\t{form}\t_\t{upos}\t_\t_\t{head}\t{deprel}\t_\t_\n")
            f.write("\n")

    print(f"✅ Projected POS tags saved to {paths['PROJECTED_FILE']}.")
    
    return projected_POS

def evaluate_POS(predicted_POS, gold_POS):
    """
    Evaluates accuracy of the projected POS tags against gold standard UD test
    data for the target language.
    Assuming we have an actual trained tagger for the target language, we can just
    get the gold standard as the result of said tagger.
    """
    total = 0
    correct = 0
    sent_id = 0
    token_idx = 0

    with open(gold_POS, 'r', encoding='utf-8') as f_gold:
        for line in f_gold:
            if line.startswith("#"):
                continue
            if not line.strip():
                sent_id += 1
                token_idx = 0
                continue
            parts = line.strip().split("\t")
            if len(parts) > 3 and parts[0].isdigit():
                gold = parts[3]  
                key = (sent_id, token_idx)

                if key in predicted_POS:
                    predicted_word, predicted_pos = predicted_POS[key]
                else:
                    predicted_word, predicted_pos = "UNK", "UNK" 
                
                if predicted_pos == gold:
                    correct += 1
                total += 1
                token_idx += 1

    accuracy = (correct / total * 100) if total > 0 else 0.0
    print(f"> Evaluated {total} tokens. Correct: {correct}")
    return accuracy

def setup_POS(src_code, tgt_code):
    """Helper function to set file names for the specific languagees to work with."""
    results_dir = "./results"
    os.makedirs(results_dir, exist_ok=True)  # Ensure results directory exists
    return {
        "SRC_TAGGED": f"{results_dir}/tagged.{src_code}.conllu",
        "TGT_TAGGED": f"{results_dir}/tagged.{tgt_code}.conllu",
        "PARALLEL_FILE" : f"{results_dir}/tokenized.{src_code}-{tgt_code}",
        "FASTALIGN_FILE": f"{results_dir}/fast-aligned.{src_code}-{tgt_code}",
        "PROJECTED_FILE": f"{results_dir}/projected_{src_code}-{tgt_code}.conllu"
    }

if __name__ == "__main__":
    # using Spanish -> Portuguese
    SRC_CODE = "es"
    TGT_CODE = "pt"

    parse_crosslingually(SRC_CODE, TGT_CODE)
    