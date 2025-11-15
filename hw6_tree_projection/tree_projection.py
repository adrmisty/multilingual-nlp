#!/usr/bin/env python3
#coding: utf-8

import sys
from collections import defaultdict
from collections import defaultdict, Counter

# parameters
source_filename, target_filename, alignment_filename = sys.argv[1:4]

# number of sentences -- in PUD it is always 1000
SENTENCES = 1000

# field indexes
ID = 0
FORM = 1
LEMMA = 2
UPOS = 3
XPOS = 4
FEATS = 5
HEAD = 6
DEPREL = 7

# returns dict[source_id] = [target_id_1, target_id_2, target_id_3...]
# and a reverse one as well
# TODO depending on what type of alignment you use, you may not need to have a list of aligned tokens -- maybe there is at most one, or even exactly one?
def read_alignment(al):
    line = al.readline()
    src2tgt = defaultdict(set)
    tgt2src = defaultdict(set)
    for pair in line.strip().split():
        src, tgt = pair.split('-')
        src, tgt = int(src), int(tgt)
        src2tgt[src].add(tgt)
        tgt2src[tgt].add(src)
    return (src2tgt, tgt2src)

# returns a list of tokens, where each token is a list of fields;
# ID and HEAD are covnerted to integers and switched from 1-based to 0-based
# if delete_tree=True, then syntactic anotation (HEAD and DEPREL) is stripped
def read_sentence(fh, delete_tree=False):
    sentence = list()
    for line in fh:
        if line == '\n':
            # end of sentence
            break
        elif line.startswith('#'):
            # ignore comments
            continue
        else:
            fields = line.strip().split('\t')
            if fields[ID].isdigit():
                # make IDs 0-based to match alignment IDs
                fields[ID] = int(fields[ID])-1
                fields[HEAD] = int(fields[HEAD])-1
                if delete_tree:
                    # reasonable defaults:
                    fields[HEAD] = -1       # head = root
                    fields[DEPREL] = 'dep'  # generic deprel
                sentence.append(fields)
            # else special token -- continue
    return sentence

# takes list of lists as input, ie as returned by read_sentence()
# switches ID and HEAD back to 1-based and converts them to strings
# joins fields by tabs and tokens by endlines and returns the CONLL string
def write_sentence(sentence):
    result = list()
    for fields in sentence:
        # switch back to 1-based IDs
        fields[ID] = str(fields[ID]+1)
        fields[HEAD] = str(fields[HEAD]+1)
        result.append('\t'.join(fields))
    result.append('')
    return '\n'.join(result)


# ------------------------------------------------------------------ ASSIGNMENT IMPL.


def fix_tree_roots(target_sentence):
    """Ensures that I produce a rooted tree with all nodes 
    having a head assigned and no cycles."""
    if not target_sentence:
        return 0

    current_roots = [tok for tok in target_sentence if tok[HEAD] == 0]
    verb_roots = [tok for tok in current_roots if tok[UPOS] in {"VERB", "AUX"}]

    # if one of the identified roots is a verb, effectively make root
    if verb_roots:
        true_root = verb_roots[0]
    else:
        # otherwise make the first verb
        verbs = [tok for tok in target_sentence if tok[UPOS] in {"VERB", "AUX"}]
        if verbs:
            true_root = verbs[0]
        else:
            # FALLBACK: first element
            true_root = target_sentence[0]

    true_root[HEAD] = 0
    true_root[DEPREL] = "root"

    # fix the ones that are not the actual root
    for tok in target_sentence:
        if tok is not true_root and tok[HEAD] == 0:
            tok[HEAD] = true_root[ID]
            if tok[DEPREL] == "root" or tok[DEPREL] == "dep":
                tok[DEPREL] = "dep"

    return 1

def guess_deprel(target_tokens, token, token_id):
    """Guesses deprel for unprojected dependencies (V2)."""
    # TODO improve deprel guess heuristics
    upos = token[UPOS]
    prev = target_tokens.get(token_id - 1)
    next_ = target_tokens.get(token_id + 1)

    if upos == "VERB":
        token[DEPREL] = "root"
        token[HEAD] = 0

    elif upos == "NOUN":
        if prev and prev[UPOS] == "DET":
            token[DEPREL] = "nsubj"
        elif next_ and next_[UPOS] == "VERB":
            token[DEPREL] = "obj"
        else:
            token[DEPREL] = "nsubj"
        token[HEAD] = 0  # fallback

    elif upos == "ADJ":
        if next_ and next_[UPOS] == "NOUN":
            token[DEPREL] = "amod"
            token[HEAD] = next_[ID]
        else:
            token[DEPREL] = "xcomp"
            token[HEAD] = 0

    elif upos == "ADV":
        token[DEPREL] = "advmod"
        token[HEAD] = 0

    elif upos == "ADP":
        token[DEPREL] = "case"
        if next_:
            token[HEAD] = next_[ID]
        else:
            token[HEAD] = 0

    elif upos == "DET":
        token[DEPREL] = "det"
        if next_:
            token[HEAD] = next_[ID]
        else:
            token[HEAD] = 0

    else:
        token[DEPREL] = "dep"
        token[HEAD] = 0
        
        
def is_cycle(start, head, target_tokens):
    """Traverses tree upwards from a child through its head
    to check whether a cycle is created for this setting."""
    visited = set()
    while head != -1:
        if head == start or head in visited:
            return True
        visited.add(head)
        # update head
        head = target_tokens.get(head, [None] * 8)[HEAD]
    return False

with open(source_filename) as source_file, open(target_filename) as target_file, open(alignment_filename) as alignment_file:
    stats = Counter()
    sentence_idx = 0

    while True:

        #print(f"\t> Processing sentence {sentence_idx}", file=sys.stderr)
        sentence_idx += 1

        source_sentence = read_sentence(source_file)
        target_sentence = read_sentence(target_file, delete_tree=True)
        if not source_sentence or not target_sentence:
            break
        (src2tgt, tgt2src) = read_alignment(alignment_file)
        
        # TODO do the projection
        # iterate over source tokens
        # TODO maybe you want to iterate over target tokens?
        source_tokens = {tok[ID]: tok for tok in source_sentence}
        target_tokens = {tok[ID]: tok for tok in target_sentence}

        for target_token in target_tokens.values():
            target_id = target_token[ID]
            aligned_sources = tgt2src.get(target_id, [])
            projected = False
            
            for source_id in aligned_sources:
                source_token = source_tokens.get(source_id)
                if not source_token:
                    continue
                
                # TODO copy source deprel to target deprel?
                # target_sentence[target_token_id][DEPREL] = ...
                # TODO set target head to something
                # source_token_head = source_token[HEAD]
                source_head_id = source_token[HEAD]
                if source_head_id == -1:
                    continue
                source_deprel_id = source_token[DEPREL]

                # TODO these are IDs of all tokens aligned to the source_token_head
                # (depending on the alignment type, the list may be empty, have 1 member, or multiple members)
                # potential_heads = src2tgt[source_token_head]
                aligned_heads_ids = src2tgt.get(source_head_id, [])

                if aligned_heads_ids:
                    for candidate_id in aligned_heads_ids:
                        # TODO you should also make sure not to produce cycles
                        if candidate_id != target_id: 
                            if not is_cycle(target_id, candidate_id, target_tokens):
                                target_token[HEAD] = candidate_id
                                target_token[DEPREL] = source_deprel_id
                                projected = True
                                stats['projected_pos'] += 1
                                break    
                            else:
                                stats['cycles_avoided'] += 1
                    if projected:
                        break
                
                # TODO guess deprels somehow?
                if not projected:
                    # do this with the UPOS
                    #apply for noun, verb and deprel
                    guess_deprel(target_tokens, target_token, target_id)                    
                    # set it as 0 just in case
                    # avoid -1
                    target_token[HEAD] = 0
                    stats['guessed_deprels'] += 1

        
        fixed_roots = fix_tree_roots(target_sentence)
        stats['fixed_roots'] += fixed_roots
        stats['total_sentences'] = sentence_idx

        print(write_sentence(target_sentence))

# for debugging
print("> Tree projection finished!", file=sys.stderr)
for key, val in stats.items():
    print(f"# {key}: {val}", file=sys.stderr)
