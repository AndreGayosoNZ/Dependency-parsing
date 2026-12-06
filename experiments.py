"""
Model comparison for the report.

This script trains several configurations of the ParserMLP model and saves,
for each one, the accuracy on the development set and the UAS / LAS on the
test set in the file results.csv.

Usage:
    python experiments.py          (15 epochs maximum per model)
    python experiments.py 5        (5 epochs maximum per model)
"""

import sys
import csv
import tensorflow as tf

from conllu_reader import ConlluReader
from algorithm import ArcEager
from model import ParserMLP
from postprocessor import PostProcessor
from conll18_ud_eval import load_conllu_file, evaluate


EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 15

# Configurations to compare. Each one changes something with respect to model A.
configurations = [
    {"name": "A (base)",      "word_emb": 200, "hidden": 256, "feats": 2, "dropout": 0.3},
    {"name": "B (3+3 feats)", "word_emb": 200, "hidden": 256, "feats": 3, "dropout": 0.3},
    {"name": "C (smaller)",   "word_emb": 100, "hidden": 128, "feats": 2, "dropout": 0.3},
    {"name": "D (dropout)",   "word_emb": 200, "hidden": 256, "feats": 2, "dropout": 0.5},
]


# 1. Read the data (only once)
reader = ConlluReader()
train_trees = reader.read_conllu_file("en_partut-ud-train_clean.conllu", inference=False)
dev_trees = reader.read_conllu_file("en_partut-ud-dev_clean.conllu", inference=False)
train_trees = reader.remove_non_projective_trees(train_trees)
dev_trees = reader.remove_non_projective_trees(dev_trees)

# 2. Generate the training samples with the oracle (only once, it is slow)
arc_eager = ArcEager()
train_samples = []
for tree in train_trees:
    train_samples += arc_eager.oracle(tree)

dev_samples = []
for tree in dev_trees:
    dev_samples += arc_eager.oracle(tree)

print("Training samples:", len(train_samples))
print("Development samples:", len(dev_samples))

gold_test = load_conllu_file("en_partut-ud-test_clean.conllu")
postprocessor = PostProcessor()

# 3. Train and evaluate each configuration
results = []

for config in configurations:
    print("\n==================================================")
    print("Training model", config["name"])


    # Same random seed for every model, so the comparison is fair
    tf.keras.utils.set_random_seed(42)

    model = ParserMLP(word_emb_dim=config["word_emb"], hidden_dim=config["hidden"],
                      epochs=EPOCHS, batch_size=64)
    model.nstack_feats = config["feats"]
    model.nbuffer_feats = config["feats"]
    model.dropout = config["dropout"]

    # Training
    history = model.train(train_samples, dev_samples)
    val_loss = history.history["val_loss"]
    epochs_run = len(val_loss)
    best_epoch = val_loss.index(min(val_loss)) + 1

    # Accuracy on the development set
    dev_results = model.evaluate(dev_samples)

    # Prediction on the test set (we read it again, because run() changes the tokens)
    test_trees = reader.read_conllu_file("en_partut-ud-test_clean.conllu", inference=True)
    predicted_trees = model.run(test_trees)
    reader.write_conllu_file("exp_output.conllu", predicted_trees)

    # Repair ill-formed trees and evaluate with the official script
    corrected_trees = postprocessor.postprocess("exp_output.conllu")
    reader.write_conllu_file("exp_output_postprocessed.conllu", corrected_trees)
    scores = evaluate(gold_test, load_conllu_file("exp_output_postprocessed.conllu"))

    row = {
        "model": config["name"],
        "word_emb": config["word_emb"],
        "hidden": config["hidden"],
        "feats (stack+buffer)": str(config["feats"]) + "+" + str(config["feats"]),
        "dropout": config["dropout"],
        "epochs run": epochs_run,
        "best epoch": best_epoch,
        "dev action acc": round(100 * dev_results["action_accuracy"], 2),
        "dev label acc": round(100 * dev_results["dep_accuracy"], 2),
        "test UAS": round(100 * scores["UAS"].f1, 2),
        "test LAS": round(100 * scores["LAS"].f1, 2),
    }
    results.append(row)
    print("Result:", row)

# 4. Save all the results in a CSV file and print a summary table
with open("results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("\n\n================ SUMMARY ================")
print(f"{'Model':<15}{'Action acc':>12}{'Label acc':>12}{'UAS':>8}{'LAS':>8}{'Best ep.':>10}")
for row in results:
    print(f"{row['model']:<15}{row['dev action acc']:>12}{row['dev label acc']:>12}"
          f"{row['test UAS']:>8}{row['test LAS']:>8}{row['best epoch']:>10}")
print("\nResults saved in results.csv")
