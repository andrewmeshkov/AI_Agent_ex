import nltk
from nltk.metrics.distance import edit_distance
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate import meteor_score


def levenshtein_distance(ref_str, cand_str):
    return edit_distance(ref_str, cand_str)


def accuracy(ref_str, cand_str):
    ref_words = ref_str.split()
    cand_words = cand_str.split()
    correct_count = 0
    for word in cand_words:
        if word in ref_words:
            correct_count += 1
    if len(cand_words) == 0:
        return 0.0
    return correct_count / len(cand_words)


def tree_edit_distance(ref_str, cand_str):
    pass


def bleu_score(reference, candidate):
    return sentence_bleu(reference, candidate, smoothing_function=SmoothingFunction().method1)


def f1_score(ref_str, cand_str):
    ref_words = ref_str.split()
    cand_words = cand_str.split()
    common_words = set(cand_words) & set(ref_words)
    if len(cand_words) == 0:
        precision = 0.0
    else:
        precision = len(common_words) / len(cand_words)
    if len(ref_words) == 0:
        recall = 0.0
    else:
        recall = len(common_words) / len(ref_words)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def meteor_metric(reference, candidate):
    return meteor_score.meteor_score([reference], candidate)
