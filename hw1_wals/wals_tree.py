import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import sys
from wals_data import load_from_wals

def cluster(langs_data : pd.DataFrame):
    """
    Given a set of languages and their respective features and values, perform hierarchical clustering.

    Parameters
    ----------
    languages : DataFrame
        selection of languages and their related data from the WALS database

    Returns
    ----------
    hierarchy : ndarray
        hierarchical clustering encoded as a linkage matrix (see: https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html)
    features : ndarray
        values of features of selected languages as a matrix
    """
    # matrix of language-features/values
    lang_features = langs_data.pivot_table(index="Name_y", columns="Feature_ID", values="Value", aggfunc="first").fillna(0)

    # matrix of distances between languages
    distances = 1 - cosine_similarity(lang_features)

    # matrix for hierarchical clustering
    hierarchy = linkage(distances, method="average")

    return hierarchy, lang_features

def induce_tree(langs_data):
    """
    Induces and plots an induced typological tree for a set of languages.

    Parameters
    ----------
    langs_data : DataFrame
        selection of languages and their related data from the WALS database
    """
    # compute distances between languages
    # & perform hierarchical clustering
    hierarchy, features = cluster(langs_data)

    # plot hierarchical language clusters as a dendrogram (genealog. tree!)
    plt.figure(figsize=(12, 8))
    dendrogram(hierarchy, labels=features.index, leaf_rotation=90, leaf_font_size=12)
    plt.title("(Induced) Genealogical Tree")

    plt.xlabel("Languages")
    plt.ylabel("Distance")
    plt.show()


def genealogical_tree(languages_names):
    """
    Given a set of languages, induce a genealogical tree based on
    their typological features and their values.

    Parameters
    ----------
    languages_names : list
        list of language names, in English
    """

    # 1. load all required datasets from WALS
    # and select languages
    languages_data = load_from_wals(languages_names)

    # 2. generate a genealogical tree
    # from clustered language data
    # based on typological features 
    induce_tree(languages_data)


# from terminal
if __name__ == "__main__":
    """
    Induces a genealogical tree from a set of languages, based on their typological features.

    Feature and language datasets downloaded from the World Atlas of Language Structures (WALS) database,
    version v2020.4.
    > Dryer, Matthew S. & Haspelmath, Martin (eds.) 2013. The World Atlas of Language Structures Online. Leipzig: Max Planck Institute for Evolutionary Anthropology. (Available online at https://wals.info)

    Parameters
    ----------
    languages : list
        list of language names to analyze the typological features of, see: https://wals.info/languoid

    Author
    -------
    - Adriana Rodríguez Flórez
    - adrirflorez@gmail.com
    - Course: NPFL100 Variability of languages in time and space
    - Version: ÚFAL 24/25; October 2024 
    """

    if len(sys.argv) < 2:
        print("(!) Run: python main.py <language1> <language2> ... <languageN>\n")
        sys.exit(1)

    languages = sys.argv[1:]
    if len(languages) < 2:
        print("(!) Not enough languages to induce a genealogical tree from.\n")
        sys.exit(1)
    
    languages = list(map(str.capitalize, languages)) # uppercase initials
    genealogical_tree(languages)

# -------------- test langs

european = [
    "English", "German", "Dutch", "Swedish", "Danish", "Norwegian",
    "French", "Spanish", "Portuguese", "Italian", "Romanian", "Russian",
    "Polish", "Czech", "Slovak", "Bulgarian", "Greek", "Hungarian",
    "Finnish", "Icelandic", "Latvian", "Lithuanian", "Albanian", 
    "Serbian", "Croatian", "Bosnian"
]
asian = [
    "Mandarin", "Cantonese", "Shanghainese", "Japanese", "Korean", "Hindi",
    "Bengali", "Punjabi", "Urdu", "Marathi", "Thai", "Khmer", "Lao",
    "Vietnamese", "Burmese", "Hmong", "Arabic", "Hebrew", "Amharic", 
    "Telugu", "Tamil", "Gujarati", "Sinhalese", "Pashto", "Farsi", 
    "Malay", "Javanese", "Tagalog"
]
romance = [
    "Asturian", "French", "Spanish", "Portuguese", "Italian", "Romanian", "Galician",
    "Catalan", "Occitan", "Galician", "Ladino", "Sicilian", "Sardinian", "Venetian"
]
slav = [
    "Russian", "Polish", "Czech", "Slovak", "Bulgarian", "Macedonian"
    "Serbian", "Croatian", "Bosnian", "Ukrainian", "Belarusian", "Macedonian", "Slovene"
]
