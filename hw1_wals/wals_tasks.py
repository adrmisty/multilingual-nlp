from wals_data import load_from_wals, similarity_matrix
from scipy.spatial.distance import pdist, squareform
import numpy as np
import sys

def most_similar_languages(code, wals, top_k=5):
    """
    Finds the most similar languages to the given language based on feature similarity.
    
    Parameters
    ----------
    code : str
        language code for which we'd like to find the most similar languages
    wals : DataFrame
        WALS feature data for all languages
    top_k : int
        number of top-k languages we'd liek to retrieve for [code] language
    
    Returns
    ----------
    top_langs : list
        list of tuples (language code - similarity score) of best top-k languages
            most similar to the one given as an argument
    """
    features, similarities = similarity_matrix(wals)
    lang_index = list(features.index)
    
    if code not in lang_index:
        print(f"(!) Language {code} not found in WALS dataset.")
        return []
    else:
        print(f"\n> Most similar language to: [{code}]")
    similarities = similarities[lang_index.index(code)]
    sorted_indices = np.argsort(similarities)[::-1][1:top_k+1] 

    top_langs = [(lang_index[i], wals_data[wals_data["Language_ID"] == lang_index[i]]["Name_y"].values[0], similarities[i]) for i in sorted_indices]
    return top_langs


def genus_centroid(genus, wals):
    """
    Finds the centroid language of a given genus, that is: 
    language most similar to other languages of the genus
    
    Parameters
    ----------
    genus : str
        name of the language genus, i.e. "Slavic"
    wals : DataFrame
        WALS feature data for all languages
    
    Returns
    ----------
    centroid_code : str
        code of the language identified as the centroid of the genus
    """
    print("\n> Centroid of genus: " + genus)
    genus_data = wals[wals["Genus"] == genus]
    lang_features, _ = similarity_matrix(genus_data)
    
    dist_matrix = squareform(pdist(lang_features, metric='euclidean'))
    centroid_index = np.argmin(dist_matrix.sum(axis=1))
    centroid_code = lang_features.index[centroid_index]
    centroid_name = wals_data[wals_data["Language_ID"] == centroid_code]["Name_y"].values[0]

    return centroid_code, centroid_name


def weirdest_language(genus, wals):
    """
    Finds the most typologically unique language globally or within a genus    
    Parameters
    ----------
    genus : str
        name of the language genus, i.e. "Slavic"
        if None given, the weirdest language is computed for all languages
    wals : DataFrame
        WALS feature data for all languages
    
    Returns
    ----------
    weirdo_code : str
        code of the language identified as the weirdo :-)
    """

    if genus:
        print("\n> Weirdest language in genus: " + genus)
        wals = wals[wals["Genus"] == genus]
    else:
        print("\n> Weirdest language globally: ")
    lang_features, _ = similarity_matrix(wals)
    dist_matrix = squareform(pdist(lang_features, metric='euclidean'))
    weirdo_code = lang_features.index[np.argmax(dist_matrix.sum(axis=1))]
    weirdo_name = wals_data[wals_data["Language_ID"] == weirdo_code]["Name_y"].values[0]

    return weirdo_code, weirdo_name


def wals_tasks(lang_code, genus):
    """
    Perform tasks 1-3 as explained in the statement for assignment 1:
        Task 1: input = WALS code of one language, output = WALS code and similarity scores for most similar languages.
        Task 2: input = genus (e.g. "Slavic"), output = centroid language of that genus, i.e. a language most similar to other languages of the genus
        Task 3: find the weirdest language, i.e. most dissimilar to any other language (for whole WALS, or for a given language genus/family)

    Parameters
    ----------
    lang_code : str
        code of the language for which we'd like to get the most similar one
    genus : str
        name of the genus for which we'd like to find the language most similar to it
    
    Author
    -------
    - Adriana Rodríguez Flórez
    - adrirflorez@gmail.com
    - Course: NPFL120 Multilingual NLP
    - Version: ÚFAL 24/25; February 2025 
    """

    # 1. load all language data from wals
    languages_data = load_from_wals(None)

    # task 1: get most similar languages to a given language code
    print(most_similar_languages(lang_code, languages_data))

    # task 2: identify centroid language of a given genus
    print(genus_centroid(genus, languages_data))

    # taks 3: get the ""weirdest"" language
    # -> typologically unique and different
    # both globally and for a genus
    print(weirdest_language(None, languages_data))
    print(weirdest_language(genus, languages_data))


if __name__ == "__main__":
    wals_data = load_from_wals(None)
    
    if len(sys.argv) < 2:
        print("(!) Run: python wals_tasks.py <lang_code> <genus>\n")
        sys.exit(1)

    params = sys.argv[1:]
    if len(params) < 2:
        print("(!) We need both the language code for [task 1] and genus name for [task 2].\n")
        sys.exit(1)
    
    params = list(params)
    code = params[0].lower()
    genus = params[1].capitalize()

    wals_tasks(code, genus)


# -------------- test langs and genus

languages = ["bsq", "eng", "deu", "fra", "spa", "ita", "rus", "por", "nld", "swe", "tur"]
genus = ["Germanic", "Semitic", "Romance", "Slavic", "Turkic", "Uralic", "Sino-Tibetan", "Austronesian", "Afro-Asiatic", "Mayan"]

