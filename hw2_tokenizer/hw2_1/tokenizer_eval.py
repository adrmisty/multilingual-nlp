import os
from sklearn.metrics import precision_recall_fscore_support

def load_tokens(file_path):
    """
    Loads tokenized text (from a .txt file), result of a UDPipe tokenization process.

    Parameters
    ----------
    file_path : str
        path of the .txt file with the tokens
    """
    tokens = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            # token in the second column!
            tokens.append(line.split("\t")[1])
    return tokens

def align_tokens(tokenized_text):
    """
    Converts a list of tokens into a list of token boundary positions.
    Rather than checking whether {token1}=={token2} [because token arrays
    might differ in size so we cannot do a 1:1 comparison], we check whether
    boundaries are equal."""
    boundaries = set()
    position = 0
    for token in tokenized_text:
        position += len(token)
        # end of token
        boundaries.add(position)
    return boundaries

def accuracy(expected_tokens, results, lang, token_lang):
        """
        Computes the accuracy of the results of a tokenizer against actual
        manual tokenization and segmentation of the same texts.

        Parameters
        ----------
        expected_tokens : list
            array of actual tokens of a sentence in a language
        results : list
            array of resulting tokens from UDPipe tokenization process
            (not necessarily with a tokenizer of the same language)´
        
        Returns
        -------
        precision, recall, f1, token difference : dict
            values of accuracy measurements stored in a dictionary
        """
        correct_tokens = sum(1 for token in results if token in expected_tokens)
        
        precision = correct_tokens / len(results) if results else 0
        recall = correct_tokens / len(expected_tokens) if expected_tokens else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        token_difference = abs(len(results) - len(expected_tokens))

        return {
            "Language" : lang.capitalize(),
            "Tokenizer language" :  token_lang.capitalize(),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-score": round(f1, 4),
            "Token difference": token_difference
        }

def evaluate(manual_dir, result_dir):
    """
    Compares the results of my selected tokenizers,
    against actually, manually annotated and segmented data
    in the language.
    """
    langs = ["cantonese", "buryat", "sorbian"]
    token_langs = ["mandarin", "russian", "polish"]
    
    for i in range(0,len(langs)):
        manual_file = os.path.join(manual_dir, f"{langs[i]}.txt")
        result_file = os.path.join(result_dir, f"{langs[i]}-tokenized.txt")

        good_tokens = load_tokens(manual_file)
        tokens = load_tokens(result_file)

        print(accuracy(good_tokens, tokens, langs[i], token_langs[i]))

if __name__ == "__main__":
    evaluate("./data/conllu/", "./results/")
