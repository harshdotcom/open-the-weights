"""The world of Minnow: every text the model learns from is written by this file.

Forty people live in the village of Neelpur. The facts never change, so we can
check later what the model has learned and what it has only guessed.
"""
import random

FOOD = ["mangoes", "rice", "honey", "bananas", "soup", "bread", "nuts", "cake", "apples", "cheese"]
ANIMAL = ["a grey cat", "a brown dog", "a small goat", "a green parrot", "a white horse",
          "a black crow", "a tiny mouse", "a fat duck", "a red hen", "an old donkey"]
WORK = {"baker": "bakes bread", "fisherman": "catches fish", "teacher": "teaches the children",
        "farmer": "grows bananas", "doctor": "helps sick people", "builder": "builds houses",
        "singer": "sings songs", "driver": "drives a bus", "painter": "paints walls",
        "tailor": "makes shirts"}
COLOUR = ["red", "blue", "green", "yellow", "white", "orange", "pink", "black"]

# the seven friends you will meet in the lessons
PEOPLE = {  # name: (word for the person, their, food, animal, job, colour)
    "Asha":  ("she", "her", "mangoes", "a grey cat", "baker", "red"),
    "Ravi":  ("he", "his", "rice", "a brown dog", "fisherman", "blue"),
    "Meera": ("she", "her", "honey", "a small goat", "teacher", "green"),
    "Kabir": ("he", "his", "bananas", "a green parrot", "farmer", "yellow"),
    "Zoya":  ("she", "her", "soup", "a white horse", "doctor", "white"),
    "Dev":   ("he", "his", "bread", "a black crow", "builder", "orange"),
    "Tara":  ("she", "her", "nuts", "a tiny mouse", "singer", "pink"),
}
# and the rest of the village: their facts are drawn once, with a fixed seed
_r = random.Random(7)
for _names, _he, _his in (
        ("Anu Bela Chitra Diya Esha Gita Hema Isha Jaya Kiran Lata Mina Nila Pooja Rekha Sita Uma",
         "she", "her"),
        ("Arun Bala Chand Eknath Farhan Gopal Hari Imran Jai Lalit Mohan Nikhil Omar Prem Raju Sam",
         "he", "his")):
    for _n in _names.split():
        PEOPLE[_n] = (_he, _his, _r.choice(FOOD), _r.choice(ANIMAL), _r.choice(list(WORK)),
                      _r.choice(COLOUR))
FRIENDS = list(PEOPLE)[:7]

PLACES = ["the river", "the market", "the school", "the old bridge", "the forest", "the hill", "the well"]
THINGS = ["a lamp", "a red ball", "an old key", "a blue kite", "a wooden box", "a silver coin", "a long rope"]
FEEL = ["happy", "tired", "hungry", "sad", "proud"]
WHEN = ["One morning", "One evening", "On a hot day", "After the rain", "In the night"]


def story(r):
    a, b = r.sample(list(PEOPLE), 2)
    he, his, food, animal, job, colour = PEOPLE[a]
    He, animal_word = he.capitalize(), animal.split()[-1]
    place, thing = r.choice(PLACES), r.choice(THINGS)
    thing_word = "the " + thing.split(" ", 1)[1]
    first = r.choice([
        f"{r.choice(WHEN)}, {a} went to {place}.",
        f"{r.choice(WHEN)}, {a} walked to {place} with {his} {animal_word}.",
        f"{a} is a {job}. {He} {WORK[job]} every day.",
        f"{a} has {animal}. The {animal_word} follows {a} everywhere.",
        f"{a} wears a {colour} shirt. {He} was at {place}.",
    ])
    middle = r.choice([
        f"{He} found {thing} near {place}. {He} gave {thing_word} to {b}.",
        f"{He} lost {thing}. {b} looked for {thing_word} near {place}. At last {b} found {thing_word}.",
        f"{He} was hungry. {b} gave {a} some {food}. {a} likes {food} very much.",
        f"{b} was there too. {a} and {b} talked for a long time.",
        f"{He} saw {b} under a tree. {b} was {r.choice(FEEL)}. {a} gave {b} some {PEOPLE[b][2]}.",
    ])
    last = r.choice([
        f"{b} said, \"Thank you, {a}!\"", f"{a} was {r.choice(FEEL[:1] + FEEL[4:])}.",
        f"Then {he} went home.", f"Then {a} and {b} went home.",
        f"{a} ate {food} that night.", f"The {animal_word} slept well.",
    ])
    return f"{first} {middle} {last}"


def questions(people=None):
    """Every fact of the village as a question and an answer, for some people or for all."""
    out = []
    for a in people or PEOPLE:
        he, his, food, animal, job, colour = PEOPLE[a]
        out += [(f"What does {a} like to eat?", f"{a} likes {food}."),
                (f"Which animal does {a} have?", f"{a} has {animal}."),
                (f"What is the work of {a}?", f"{a} is a {job}."),
                (f"Which colour does {a} wear?", f"{a} wears {colour}.")]
    return out


def stories(n, seed=0):
    r = random.Random(seed)
    return [story(r) for _ in range(n)]


if __name__ == "__main__":
    for s in stories(4):
        print(s)
