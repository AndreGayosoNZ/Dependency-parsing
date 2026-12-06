
from conllu_reader import ConlluReader
from algorithm import ArcEager
from postprocessor import PostProcessor
from conll18_ud_eval import load_conllu_file, evaluate
import tensorflow as tf

#random seed for reproducibility
SEED = 42
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

def read_file(reader, path, inference):
    trees = reader.read_conllu_file(path, inference)
    print(f"Read a total of {len(trees)} sentences from {path}")
    print (f"Printing the first sentence of the training set... trees[0] = {trees[0]}")
    for token in trees[0]:
        print (token)
    print ()
    return trees

def print_uas_las_table(evaluation):
    print("\nMetric     | Precision |    Recall |  F1 Score | AlignedAcc")
    print("-----------+-----------+-----------+-----------+-----------")

    for metric in ["UAS", "LAS"]:
        score = evaluation[metric]

        aligned_acc = (
            f"{100 * score.aligned_accuracy:10.2f}"
            if score.aligned_accuracy is not None
            else ""
        )

        print("{:11}|{:10.2f} |{:10.2f} |{:10.2f} |{}".format(
            metric,
            100 * score.precision,
            100 * score.recall,
            100 * score.f1,
            aligned_acc
        ))


"""
ALREADY IMPLEMENTED
Read and convert CoNLLU files into tree structures
"""
# Initialize the ConlluReader
reader = ConlluReader()
train_trees = read_file(reader,path="en_partut-ud-train_clean.conllu", inference=False)
dev_trees = read_file(reader,path="en_partut-ud-dev_clean.conllu", inference=False)
test_trees = read_file(reader,path="en_partut-ud-test_clean.conllu", inference=True)

"""
We remove the non-projective sentences from the training and development set,
as the Arc-Eager algorithm cannot parse non-projective sentences.

We don't remove them from test set set, because for those we only will do inference
"""
train_trees = reader.remove_non_projective_trees(train_trees)
dev_trees = reader.remove_non_projective_trees(dev_trees)

print ("Total training trees after removing non-projective sentences", len(train_trees))
print ("Total dev trees after removing non-projective sentences", len(dev_trees))

#Create and instance of the ArcEager
arc_eager = ArcEager()

print ("\n ------ TODO: Implement the rest of the assignment ------")

# TODO: Complete the ArcEager algorithm class.
# 1. Implement the 'oracle' function and auxiliary functions to determine the correct parser actions.
#    Note: The SHIFT action is already implemented as an example.
#    Additional Note: The 'create_initial_state()', 'final_state()', and 'gold_arcs()' functions are already implemented.
# 2. Use the 'oracle' function in ArcEager to generate all training samples, creating a dataset for training the neural model.
# 3. Utilize the same 'oracle' function to generate development samples for model tuning and evaluation.

# TODO: Implement the 'state_to_feats' function in the Sample class.
# This function should convert the current parser state into a list of features for use by the neural model classifier.

# TODO: Define and implement the neural model in the 'model.py' module.
# 1. Train the model on the generated training dataset.
# 2. Evaluate the model's performance using the development dataset.
# 3. Conduct inference on the test set with the trained model.
# 4. Save the parsing results of the test set in CoNLLU format for further analysis.

# TODO: Utilize the 'postprocessor' module (already implemented).
# 1. Read the output saved in the CoNLLU file and address any issues with ill-formed trees.
# 2. Specify the file path: path = "<YOUR_PATH_TO_OUTPUT_FILE>"
# 3. Process the file: trees = postprocessor.postprocess(path)
# 4. Save the processed trees to a new output file.


# IMPLEMENTATION OF THE TODOs

import sys
from model import ParserMLP

# 1. Training and development samples with the oracle
# (each Sample stores a deepcopy of the state, see ArcEager.oracle)
train_samples = [sample for tree in train_trees for sample in arc_eager.oracle(tree)]
dev_samples = [sample for tree in dev_trees for sample in arc_eager.oracle(tree)]
print(f"Training samples: {len(train_samples)} | Development samples: {len(dev_samples)}")
print("Example of features of the first training sample:",
      train_samples[0].state_to_feats(), "->", train_samples[0].transition)

# 2. Model definition and training (verifying convergence on the development set)
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
model = ParserMLP(word_emb_dim=200, hidden_dim=256, epochs=EPOCHS, batch_size=64)
model.train(train_samples, dev_samples)

# 3. Evaluation of transition and label accuracy on the development set
dev_results = model.evaluate(dev_samples)

# 4. Inference on the test set and output in CoNLL-U format
OUTPUT_PATH = "test_output.conllu"
predicted_trees = model.run(test_trees)
reader.write_conllu_file(OUTPUT_PATH, predicted_trees)
print(f"Predictions saved in {OUTPUT_PATH}")

# 5. Post-processing of ill-formed trees with the PostProcessor (postprocessor.py)
#    and saving the corrected trees to a new CoNLL-U file
POSTPROCESSED_PATH = "test_output_postprocessed.conllu"
postprocessor = PostProcessor()
corrected_trees = postprocessor.postprocess(OUTPUT_PATH)
reader.write_conllu_file(POSTPROCESSED_PATH, corrected_trees)
print(f"Post-processed predictions saved in {POSTPROCESSED_PATH}")

# 6. TODO: Official evaluation (UAS / LAS) with conll18_ud_eval.py,
#    comparing the post-processed file with en_partut-ud-test_clean.conllu
GOLD_PATH = "en_partut-ud-test_clean.conllu"

#gold is the reference, system is the postprocessed model output
gold_ud = load_conllu_file(GOLD_PATH)
system_ud = load_conllu_file(POSTPROCESSED_PATH)

#Evaluate using ud eval script
evaluation = evaluate(gold_ud, system_ud)

# Display results
print("\n--- Dependency parsing evaluation ---")
print_uas_las_table(evaluation)
print()
