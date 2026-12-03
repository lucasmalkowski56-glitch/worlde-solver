"""Play Wordle in the terminal.

    python play.py        English
    python play.py fr     French (type words with or without accents)
"""

import random
import sys

from wordle.feedback import pattern_to_str
from wordle.game import WordleGame
from wordle.words import load_english, load_french, normalize

def main():
    lang = sys.argv[1].lower() if len(sys.argv) > 1 else "en"
    if lang not in ("en", "fr"):
        sys.exit("usage: python play.py [en|fr]")
    answers, allowed = load_french() if lang == "fr" else load_english()
    game = WordleGame(random.choice(answers), allowed)
    print("Guess the 5-letter word, G = green, Y = yellow, . = grey")

    while not game.is_over():
        prompt = f"Guess {len(game.history) + 1}/{game.max_guesses}: "
        try: 
            # normalize so French guesses like "élève" match the accent-free list
            pattern = game.guess(normalize(input(prompt)))
        except ValueError as error:
            print(error)
            continue
        print(" " * len(prompt) + pattern_to_str(pattern))

    if game.is_won():
        print(f"Solved in {len(game.history)}!")
    else:
        print(f"Out of guesses. The word was {game.answer.upper()}.")

if __name__ == "__main__":
    main()
