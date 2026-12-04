from conllu_token import Token
import tensorflow as tf
import numpy as np
from algorithm import ArcEager, Sample, Transition

class ParserMLP:
    """
    A Multi-Layer Perceptron (MLP) class for a dependency parser, using TensorFlow and Keras.

    This class implements a neural network model designed to predict transitions in a dependency 
    parser. It utilizes the Keras Functional API, which is more suited for multi-task learning scenarios 
    like this one. The network is trained to map parsing states to transition actions, facilitating 
    the parsing process in natural language processing tasks.

    Attributes:
        word_emb_dim (int): Dimensionality of the word embeddings. Defaults to 100.
        hidden_dim (int): Dimension of the hidden layer in the neural network. Defaults to 64.
        epochs (int): Number of training epochs. Defaults to 1.
        batch_size (int): Size of the batches used in training. Defaults to 64.

    Methods:
        train(training_samples, dev_samples): Trains the MLP model using the provided training and 
            development samples. It maps these samples to IDs that can be processed by an embedding 
            layer and then calls the Keras compile and fit functions.

        evaluate(samples): Evaluates the performance of the model on a given set of samples. The 
            method aims to assess the accuracy in predicting both the transition and dependency types, 
            with expected accuracies ranging between 75% and 85%.

        run(sents): Processes a list of sentences (tokens) using the trained model to perform dependency 
            parsing. This method implements the vertical processing of sentences to predict parser 
            transitions for each token.

        Feel free to add other parameters and functions you might need to create your model
    """

    def __init__(self, word_emb_dim: int = 100, hidden_dim: int = 64, 
                 epochs: int = 1, batch_size: int = 64):
        """
        Initializes the ParserMLP class with the specified dimensions and training parameters.

        Parameters:
            word_emb_dim (int): The dimensionality of the word embeddings.
            hidden_dim (int): The size of the hidden layer in the MLP.
            epochs (int): The number of epochs for training the model.
            batch_size (int): The batch size used during model training.
        """
        # --- Hyperparameters received from the constructor ---
        self.word_emb_dim = word_emb_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size

        # Additional hyperparameters
        self.upos_emb_dim = 25        # dimension of the UPOS embeddings
        self.nstack_feats = 2         # number of tokens taken from the top of the stack
        self.nbuffer_feats = 2        # number of tokens taken from the front of the buffer
        self.dropout = 0.3            # dropout applied after the hidden layer
        self.learning_rate = 1e-3     # Adam learning rate
        self.patience = 3             # early stopping patience (epochs without improving val_loss)
        self.lowercase = True         # lowercase word forms before mapping them to ids

        # Special symbols 
        self.PAD = "<PAD>"
        self.UNK = "<UNK>"
        self.NONE_DEP = "None"        # label used for SHIFT and REDUCE (no dependency)

        # Vocabularies (filled in train) 
        self.word2id, self.upos2id = {}, {}
        self.action2id, self.id2action = {}, {}
        self.dep2id, self.id2dep = {}, {}

        self.arc_eager = ArcEager()
        self.model = None
        self.history = None
    
    def train(self, training_samples: list['Sample'], dev_samples: list['Sample']):
        """
        Trains the MLP model using the provided training and development samples.

        This method prepares the training data by mapping samples to IDs suitable for 
        embedding layers and then proceeds to compile and fit the Keras model.

        Parameters:
            training_samples (list[Sample]): A list of training samples for the parser.
            dev_samples (list[Sample]): A list of development samples used for model validation.
        """
        # 1. Vocabularies are built ONLY from the training data
        self._build_vocabularies(training_samples)

        # 2. Samples -> numeric arrays
        Xw_train, Xp_train, ya_train, yd_train = self._samples_to_arrays(training_samples)
        Xw_dev, Xp_dev, ya_dev, yd_dev = self._samples_to_arrays(dev_samples)

        # 3. Keras model
        self.model = self._build_model()
        self.model.summary()

        # 4. Training, monitoring the development set (early stopping on val_loss)
        early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True)
        self.history = self.model.fit([Xw_train, Xp_train], [ya_train, yd_train],validation_data=([Xw_dev, Xp_dev], [ya_dev, yd_dev]), 
                                      epochs=self.epochs, batch_size=self.batch_size,callbacks=[early_stop],
                                      verbose=2) 
        return self.history

    def evaluate(self, samples: list['Sample']):
        """
        Evaluates the model's performance on a set of samples.

        This method is used to assess the accuracy of the model in predicting the correct
        transition and dependency types. The expected accuracy range is between 75% and 85%.

        Parameters:
            samples (list[Sample]): A list of samples to evaluate the model's performance.
        """
        
        #Check if the model has been trained
        if self.model is None:
            raise RuntimeError("The model must be trained before evaluating")

        if len(samples) == 0:
            raise ValueError("The evaluation set is empty. Cannot evaluate the model.")

        #Convert samples to numeric arrays
        Xw, Xp, ya, yd = self._samples_to_arrays(samples)

        #Evaluate the model
        results = self.model.evaluate(x = [Xw, Xp], y = [ya, yd], batch_size=self.batch_size, verbose=0, return_dict=True)

        #Display the evaluation results
        print("\n--- Model evaluation ---")
        print("Evaluation samples:", len(samples))

        print(f"Total loss:          {results['loss']:.4f}")
        print(f"Action loss:         {results['action_loss']:.4f}")
        print(f"Dependency loss:     {results['dep_loss']:.4f}")
        print(f"Action accuracy:     {results['action_accuracy']:.2%}")
        print(f"Dependency accuracy: {results['dep_accuracy']:.2%}")

        # 5. Return results for further analysis
        return results
    
    def run(self, sents: list['Token']):
        """
        Executes the model on a list of sentences to perform dependency parsing.

        This method implements the vertical processing of sentences, predicting parser 
        transitions for each token in the sentences.

        Parameters:
            sents (list[Token]): A list of sentences, where each sentence is represented 
                                 as a list of Token objects.
        """

        # Main Steps for Processing Sentences:
        # 1. Initialize: Create the initial state for each sentence.
        # 2. Feature Representation: Convert states to their corresponding list of features.
        # 3. Model Prediction: Use the model to predict the next transition and dependency type for all current states.
        # 4. Transition Sorting: For each prediction, sort the transitions by likelihood using numpy.argsort, 
        #    and select the most likely dependency type with argmax.
        # 5. Validation Check: Verify if the selected transition is valid for each prediction. If not, select the next most likely one.
        # 6. State Update: Apply the selected actions to update all states, and create a list of new states.
        # 7. Final State Check: Remove sentences that have reached a final state.
        # 8. Iterative Process: Repeat steps 2 to 7 until all sentences have reached their final state.


        # 1. Initialize: one initial state per sentence. 'active' holds the indices of
        #    the sentences that have not reached a final state yet.
        states = [self.arc_eager.create_initial_state(sent) for sent in sents]
        active = [i for i, st in enumerate(states) if not self.arc_eager.final_state(st)]

        none_id = self.dep2id[self.NONE_DEP]

        while active:
            batch_states = [states[i] for i in active]

            # 2-3. Features of all active states and prediction at batch level
            probs_action, probs_dep = self._predict(batch_states)

            # 4-6. Choose the most likely VALID transition for each state and apply it
            for state, p_action, p_dep in zip(batch_states, probs_action, probs_dep):
                transition = None
                for action_id in np.argsort(p_action)[::-1]:          # most likely first
                    action = self.id2action[int(action_id)]
                    if self._is_valid(action, state):
                        transition = action
                        break
                dep = None
                if transition in (ArcEager.LA, ArcEager.RA):
                    p_dep = np.array(p_dep, copy=True)
                    p_dep[none_id] = -1.0                            # an arc always needs a label
                    dep = self.id2dep[int(np.argmax(p_dep))]
                self.arc_eager.apply_transition(state, Transition(transition, dep))

            # 7. Remove the sentences that reached a final state
            active = [i for i in active if not self.arc_eager.final_state(states[i])]

        # Write the predicted arcs into the tokens. Tokens without a head keep "_" and
        # are later repaired by the PostProcessor.
        for sent, state in zip(sents, states):
            for token in sent[1:]:
                token.head = "_"
                token.dep = "_"
            for head, dep, dependent in state.A:
                sent[dependent].head = head
                sent[dependent].dep = dep
        return sents

    # Auxiliary methods

    def _norm_word(self, word: str) -> str:
        """Normalizes a word form (lowercasing), keeping special symbols untouched."""
        if self.lowercase and word not in (self.PAD, "ROOT"):
            return word.lower()
        return word

    def _build_vocabularies(self, samples: list['Sample']):
        """Creates the dictionaries word2id, upos2id, action2id and dep2id from the training samples."""
        n = self.nstack_feats + self.nbuffer_feats
        words, upos = set(), set()
        deps = set()
        for s in samples:
            feats = s.state_to_feats(self.nbuffer_feats, self.nstack_feats)
            words.update(self._norm_word(w) for w in feats[:n])
            upos.update(feats[n:])
            if s.transition.dependency is not None:
                deps.add(s.transition.dependency)

        self.word2id = {self.PAD: 0, self.UNK: 1}
        for w in sorted(words - {self.PAD}):
            self.word2id[w] = len(self.word2id)
        self.upos2id = {self.PAD: 0, self.UNK: 1}
        for p in sorted(upos - {self.PAD}):
            self.upos2id[p] = len(self.upos2id)

        actions = [ArcEager.SHIFT, ArcEager.REDUCE, ArcEager.LA, ArcEager.RA]
        self.action2id = {a: i for i, a in enumerate(actions)}
        self.id2action = {i: a for a, i in self.action2id.items()}
        self.dep2id = {self.NONE_DEP: 0}
        for d in sorted(deps):
            self.dep2id[d] = len(self.dep2id)
        self.id2dep = {i: d for d, i in self.dep2id.items()}

        print(f"Vocabularies: {len(self.word2id)} words, {len(self.upos2id)} UPOS, "
              f"{len(self.action2id)} actions, {len(self.dep2id)} dependency labels")

    def _feats_to_ids(self, feats: list[str]):
        """Converts the output of state_to_feats into two lists of ids (words and UPOS)."""
        n = self.nstack_feats + self.nbuffer_feats
        unk_w, unk_p = self.word2id[self.UNK], self.upos2id[self.UNK]
        w_ids = [self.word2id.get(self._norm_word(w), unk_w) for w in feats[:n]]
        p_ids = [self.upos2id.get(p, unk_p) for p in feats[n:]]
        return w_ids, p_ids

    def _samples_to_arrays(self, samples: list['Sample']):
        """Converts a list of samples into the numpy arrays used by Keras."""
        Xw, Xp, ya, yd = [], [], [], []
        for s in samples:
            w_ids, p_ids = self._feats_to_ids(s.state_to_feats(self.nbuffer_feats, self.nstack_feats))
            Xw.append(w_ids)
            Xp.append(p_ids)
            ya.append(self.action2id[s.transition.action])
            dep = s.transition.dependency if s.transition.dependency is not None else self.NONE_DEP
            yd.append(self.dep2id.get(dep, self.dep2id[self.NONE_DEP]))
        return (np.array(Xw, dtype="int32"), np.array(Xp, dtype="int32"),
                np.array(ya, dtype="int32"), np.array(yd, dtype="int32"))

    def _build_model(self):
        """
        Base architecture of the assignment: word and UPOS embeddings -> concatenation ->
        Dense hidden layer -> two softmax output layers (transition and dependency label).
        """
        n = self.nstack_feats + self.nbuffer_feats
        words_in = tf.keras.Input(shape=(n,), dtype="int32", name="words")
        upos_in = tf.keras.Input(shape=(n,), dtype="int32", name="upos")

        w_emb = tf.keras.layers.Embedding(len(self.word2id), self.word_emb_dim, name="word_emb")(words_in)
        p_emb = tf.keras.layers.Embedding(len(self.upos2id), self.upos_emb_dim, name="upos_emb")(upos_in)

        x = tf.keras.layers.Concatenate(name="concat")([tf.keras.layers.Flatten()(w_emb),
                                                        tf.keras.layers.Flatten()(p_emb)])
        x = tf.keras.layers.Dense(self.hidden_dim, activation="relu", name="hidden")(x)
        x = tf.keras.layers.Dropout(self.dropout)(x)

        out_action = tf.keras.layers.Dense(len(self.action2id), activation="softmax", name="action")(x)
        out_dep = tf.keras.layers.Dense(len(self.dep2id), activation="softmax", name="dep")(x)

        model = tf.keras.Model(inputs=[words_in, upos_in], outputs=[out_action, out_dep])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
                      loss=["sparse_categorical_crossentropy", "sparse_categorical_crossentropy"],
                      metrics=[["accuracy"], ["accuracy"]])
        return model

    def _predict(self, states: list):
        """Returns the action and dependency probabilities for a batch of states."""
        Xw, Xp = [], []
        for st in states:
            w_ids, p_ids = self._feats_to_ids(Sample(st, None).state_to_feats(self.nbuffer_feats,
                                                                              self.nstack_feats))
            Xw.append(w_ids)
            Xp.append(p_ids)
        probs_action, probs_dep = self.model([np.array(Xw, dtype="int32"),
                                              np.array(Xp, dtype="int32")], training=False)
        return np.asarray(probs_action), np.asarray(probs_dep)

    def _is_valid(self, action: str, state) -> bool:
        """Checks the arc-eager preconditions of a transition in a given state."""
        if action == ArcEager.LA:
            return self.arc_eager.LA_is_valid(state)
        if action == ArcEager.RA:
            return self.arc_eager.RA_is_valid(state)
        if action == ArcEager.REDUCE:
            return self.arc_eager.REDUCE_is_valid(state)
        return len(state.B) > 0                                       # SHIFT


if __name__ == "__main__":
    
    model = ParserMLP()