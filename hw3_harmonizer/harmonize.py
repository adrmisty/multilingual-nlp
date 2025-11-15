#!/usr/bin/env python3
#coding: utf-8

import sys
import logging

logging.basicConfig(filename="harmonize.log", level=logging.INFO, format="%(asctime)s - %(message)s")

# for harmonization,
ID, FORM, LEMMA, UPOS, XPOS, FEATS, HEAD, DEPREL = range(8)

def get_upos(xpos):
    """
    Infers the universal POS (UPOS) from the English Penn Treebank POS (XPOS).
    This is done through checks of common suffixes/in-word coinciding letters
    that identify potential POS classes names.

    Parameters
    ----------
    xpos : str
        POS tag for English (Penn Treebank tagset)
    
    Returns
    -------
    upos : str
        corresponding UPOS tag
    """
    xpos = xpos.upper()
    
    if xpos.startswith("VB"):  # verbs
        return "VERB"
    elif xpos.startswith("NN"):  # nouns
        return "NOUN" if xpos in {"NN", "NNS"} else "PROPN"
    elif xpos.startswith("JJ"):  # adjectives
        return "ADJ"
    elif xpos.startswith("CC"): # conjunction
        return "CCONJ"
    elif "DT" in xpos: # determiners
        return "DET"
    elif "RB" in xpos: # adverbs
        return "ADV"
    elif "P" in xpos:
        return "PRON" if xpos!="RP" else "PART"
    elif "S" in xpos:
        return "SYM" if xpos!="POS" else "PART"
    else:
        return "X"
    
    """ hard-coded ones. should i include them as this? or just map to X all of the rest?
    elif xpos in {"IN"}:  # prepositions
        return "ADP"
    elif xpos in {"MD"}:  # auxiliaries
        return "AUX"
    elif xpos in {"CD"}:  # numerals
        return "NUM"
    elif xpos in {"UH"}:  # interjections
        return "INTJ"
    elif xpos in {"RP", "TO"}:  # particles
        return "PART"
    """


def eval_accuracy(original, harmonized):
    """
    Calculate UAS (Unlabeled Attachment Score):
    > how many words are correctly attached to their head in the dependency tree, ignoring labels
    
    and LAS (Label Attachment Score)
    > how many words are correctly attached and have the correct dependency label

    in order to evaluate accuracy before and after tagset harmonization, respectively.

    Parameters
    ----------
    original : 
    Returns
    -------
    uas : float
        unlabeled attachment score value, before tagset harmonization

    las : float
        labeled attachment score value, after tagset harmonization
    """
    heads = 0
    labels = 0
    upos = 0
    tokens = 0
    
    for orig_line, harm_line in zip(original, harmonized):
        # metadata lines
        if orig_line.startswith("#") or harm_line.startswith("#"):
            continue 
        
        orig_fields = orig_line.strip().split('\t')
        harm_fields = harm_line.strip().split('\t')
        
        # empty/unformatted lines
        if len(orig_fields) < 8 or len(harm_fields) < 8 or not orig_fields[0].isdigit():
            continue 
        
        tokens += 1
        
        # Extract relevant fields
        orig_head, orig_deprel, orig_upos = orig_fields[HEAD], orig_fields[DEPREL], orig_fields[UPOS]
        harm_head, harm_deprel, harm_upos = harm_fields[HEAD], harm_fields[DEPREL], harm_fields[UPOS]
        
        # UAS: head must be the same
        if orig_head == harm_head:
            heads += 1
        
        # LAS: head and dependency match
        if orig_head == harm_head and orig_deprel == harm_deprel:
            labels += 1
        
        # UPOS accuracy: UPOS tags match
        if orig_upos == harm_upos:
            upos += 1
    
    uas = heads /  tokens if  tokens > 0 else 0.0
    las = labels /  tokens if  tokens > 0 else 0.0
    upos_acc = upos /  tokens if  tokens > 0 else 0.0
    
    return uas, las, upos_acc

def harmonize(conllu):
    """
    Harmonizes the English tagset found in a .conllu file to Universal POS tagset.

    Returns
    -------
    uas : float
        unlabeled attachment score value, before tagset harmonization
    las : float
        labeled attachment score value, after tagset harmonization

    """
    harmony = []
    for line in conllu:
        if line.startswith("#"):
            # metadata lines in the .conllu
            harmony.append(line.strip())
            continue

        fields = line.strip().split('\t')
        if len(fields) >= 5 and fields[ID].isdigit():
            upos = fields[UPOS]

            # default X when unknown/undefined
            fields[UPOS] = get_upos(fields[XPOS])

            # this mapping is perfect, defaults to X when unknown
            # fields[UPOS] = pos_map.get(fields[XPOS], "X")
            
            if upos != fields[UPOS]:
                logging.info(f"Mapped {fields[XPOS]} -> {fields[UPOS]}")
            
            harmony.append('\t'.join(fields))
        else:
            harmony.append(line.strip())
    return harmony

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("> Usage: python harmonize.py <input_file.conllu>, i.e. python harmonize.py en-ud-dev-orig.conllu")
        sys.exit(1)
    
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        english = f.readlines()

    # harmonize + evaluate accuracy
    data_en = english.copy()
    universal = harmonize(english)
    uas, las, upos_acc = eval_accuracy(data_en, universal)

    # write harmonized .conllu
    with open("en-ud-dev-upos.conllu", "w", encoding="utf-8") as of:
        output = "\n".join(universal)
        of.write(output)
    of.close()
    
    msg = f"> Final accuracy - UAS: {uas:.4f}, LAS: {las:.4f}, UPOS Accuracy: {upos_acc:.4f}"
    logging.info(msg); print(msg)


# hard-coded, gold POS mapping. wasn't sure if i have to do this, 
# or design a function that infers this mapping from the processing of the tags
# this is the first thing i did before writing the code
# based my get_upos on this
pos_map = {       
    "DT": "DET",    # determiner
    "WDT": "DET", 
    "PDT": "DET", 

    "EX": "PRON",   # pronoun
    "PRP": "PRON", 
    "PRP$": "PRON", 
    "WP": "PRON", 
    "WP$": "PRON",

    "VB": "VERB",   # verbs
    "VBD": "VERB", 
    "VBG": "VERB", 
    "VBN": "VERB",
    "VBP": "VERB", 
    "VBZ": "VERB", 

    "NN": "NOUN",   # nouns
    "NNS": "NOUN", 
    "NNP": "PROPN", 
    "NNPS": "PROPN",

    "JJ": "ADJ",    # adjectives
    "JJR": "ADJ", 
    "JJS": "ADJ", 

    "RB": "ADV",    # adverbs
    "RBR": "ADV", 
    "RBS": "ADV", 
    "WRB": "ADV",

    "RP": "PART",   # particles
    "TO": "PART",   # (but "to" could be preposition as welll...?)
    "POS": "PART", 

    "CC": "CCONJ",  # coord. conjunction
    "IN": "ADP",    # prepositions
    "CD": "NUM",    # numeral
    "UH": "INTJ",   # interjections
    "MD": "AUX",    # auxiliaries, modals

    "FW": "X",      # others: foreign word, symbols
    "SYM": "SYM", 
    "LS": "SYM",
}
