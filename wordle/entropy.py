"""Bayesian information-gain solver."""

from pathlib import Path

import numpy as np

from wordle.feedback import NUM_PATTERNS, feedback, pattern_to_id


# ---------- the pattern table ----------

def build_pattern_matrix(guesses, answers):
    """matrix[i, j] = pattern id that guesses[i] gets when the answer is answers[j]."""
    matrix = np.empty((len(guesses), len(answers)), dtype=np.uint8)
    for r in range(len(guesses)): #rows 
        for c in range(len(answers)):
            # insert the pattern of the feedback to each loction in the matrix
            matrix[r,c] = pattern_to_id(feedback(guesses[r],answers[c]))
    return matrix


def load_pattern_matrix(guesses, answers, cache_path):
    """Load the table from disk if it exists, else build it and save it."""
    cache_path = Path(cache_path)

    if cache_path.exists():
        matrix = np.load(cache_path)
        if matrix.shape == (len(guesses), len(answers)):
            return matrix
     # if the table doesn't exist build it
    matrix = build_pattern_matrix(guesses, answers)
    np.save(cache_path, matrix)
    return matrix

class EntropySolver:

    # ---------- setup ----------
    def __init__(self, answers, allowed=None, prior=None, patterns=None, prefer_answers=True):
        self.answers = list(answers)
        self.allowed = list(allowed) if allowed is not None else self.answers
        # TODO: prior -> numpy array of floats; if None, use np.ones(len(self.answers))
        # TODO: normalize so it sums to 1  (self.prior = prior / prior.sum())
        # TODO: self.patterns = patterns, or build_pattern_matrix(...) if None
        # TODO: self.guess_index = dict {word: row number} for self.allowed
        #       (update() needs this to find a guess's row in the table)
        if prior is None:
            prior = np.ones(len(self.answers)) # If there is no prior create an array of ones 
        prior = np.asarray(prior, dtype=float)
        self.prior = prior / prior.sum() #normalize so it sums to 1

        if patterns is None: 
            #rows = guesses, columns = answers
            patterns = build_pattern_matrix(self.allowed, self.answers)
        self.patterns = patterns

        # row number of each allowed guess in the pattern table
        self.guess_index = {w: i for i, w in enumerate(self.allowed)}

        # for the tie-break: each allowed guess's position in answers (-1 if not an answer)
        answer_index = {w: j for j, w in enumerate(self.answers)}
        self.guess_to_answer = np.array([answer_index.get(w, -1) for w in self.allowed])
        self.prefer_answers = prefer_answers

        #the first guess is the same every game, so cache it
        self._opening = None
        self.reset()

    # ---------- new game ----------
    def reset(self):
        """Resest the game"""

        # boolean array filled with Trues for one per answer 
        self.alive = np.ones(len(self.answers), dtype=bool)
        self.probs = self.prior.copy()
        self.turn = 0
        pass

    # ---------- Bayes' rule ----------
    def update(self, guess: str, pattern):
        """ Bayes rule P(word | feedback) is proportional to P(feedback | word) * P(word)

        P(feedback | word) is 1 if the word would have produced this feedback
        and 0 otherwise, so we zero out inconsistent words and renormalize.
        """
        #finds the result of this guess for every possible answer
        row = self.patterns[self.guess_index[guess]]
        #keeps only answers whose entry in row is the same as the id (produced the same feedback) 
        #P(f | w), 1 or 0
        self.alive &= (row == pattern_to_id(pattern))
        #if the answer produces the same feedback keep it in probs
        # Priors * likelyhood 
        self.probs = np.where(self.alive, self.prior, 0.0)
        #the normalizer, P(f): the total probability on the words that survived
        total = self.probs.sum()
        #safety check
        if total == 0:
            raise RuntimeError("no candidates left: feedback was inconsistent")
        #Posterior P(w|f)
        self.probs /= total
        self.turn += 1
        pass

    # ----------  entropy of every guess ----------
    def expected_information(self):
        """Entropy (in bits) of the feedback each allowed guess would produce."""

        idx = np.flatnonzero(self.alive)      # indices of answers still possible
        probs = self.probs[idx]
        info = np.zeros(len(self.allowed))
        for i in range(len(self.allowed)):
            row = self.patterns[i, idx]       # pattern each candidate gives for guess i
            # dist[f] = P(f | guess i)
            dist = np.bincount(row, weights=probs, minlength=NUM_PATTERNS)
            p = dist[dist > 0] #drop empty patterns: log2(0) is undefined 
            info[i] = -np.sum(p * np.log2(p))

        return info

    # ---------- choose the guess ----------
    def next_guess(self):
        idx = np.flatnonzero(self.alive)
        #check if there is any candidates left. Can't check if the array is empty because 0 means false
        if len(idx) == 0:
            raise RuntimeError("no candidates left")
        # if there is 1 or 2 candidates left return the most probable one. 
        if len(idx) <= 2: 
            return self.answers[idx[np.argmax(self.probs[idx])]]
        #if its the first turn, save the opening guess
        if self.turn == 0 and self._opening is not None:
            return self._opening

        info = self.expected_information()
        #break ties
        best = self._pick(info)

        if self.turn == 0:
            self._opening = best
        return best

    def _pick(self, info):
        """The word with the most information; ties go to a possible answer."""
        # used for ablation experiment
        # take the first highest score
        if not self.prefer_answers:
            return self.allowed[np.argmax(info)]
        tied = np.flatnonzero(info >= info.max() - 1e-9)  # every guess tied for best
        # check which tied guesses are in the answer list
        is_answer = self.guess_to_answer[tied] >= 0
        # initiate with no guess can win 
        could_win = np.zeros(len(tied), dtype=bool)
        # for the tied guesses that are answers, check whether they're still possible
        could_win[is_answer] = self.alive[self.guess_to_answer[tied][is_answer]]
        # get the the tied guess that could win
        winners = tied[could_win]
        return self.allowed[(winners if len(winners) else tied)[0]]