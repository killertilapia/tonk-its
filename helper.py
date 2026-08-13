"""Pure helper functions for Tong-its: constants, meld validation, point counting.

No game state and no I/O here so everything is directly testable (run
``uv run helper.py`` to execute the self-tests).
"""

from pyCardDeck.cards import PokerCard

SUITS = ("Hearts", "Diamonds", "Clubs", "Spades")
# Ace first: aces are LOW in tong-its, so A-2-3 is a run and Q-K-A is not.
RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
RANK_NAMES = {
    "A": "Ace", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
    "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine", "10": "Ten",
    "J": "Jack", "Q": "Queen", "K": "King",
}
RANK_INDEX = {rank: i for i, rank in enumerate(RANKS)}
SUIT_INDEX = {suit: i for i, suit in enumerate(SUITS)}
POINTS = {rank: min(RANK_INDEX[rank] + 1, 10) for rank in RANKS}


def make_deck_cards() -> list[PokerCard]:
    """All 52 cards for a fresh stock."""
    return [
        PokerCard(suit, rank, RANK_NAMES[rank])
        for suit in SUITS
        for rank in RANKS
    ]


def card_points(card) -> int:
    return POINTS[card.rank]


def hand_points(hand) -> int:
    """Showdown tally: every card still in hand counts, melded-in-hand or not."""
    return sum(card_points(c) for c in hand)


def sort_key(card) -> tuple:
    return (SUIT_INDEX[card.suit], RANK_INDEX[card.rank])


def is_set(cards) -> bool:
    return 3 <= len(cards) <= 4 and len({c.rank for c in cards}) == 1


def is_run(cards) -> bool:
    if len(cards) < 3 or len({c.suit for c in cards}) != 1:
        return False
    indices = sorted(RANK_INDEX[c.rank] for c in cards)
    return all(b - a == 1 for a, b in zip(indices, indices[1:]))


def is_valid_meld(cards) -> bool:
    return is_set(cards) or is_run(cards)


def find_melds(hand) -> list[list]:
    """Greedily extract disjoint melds from a hand (for the AI).

    Runs are taken first, longest first, since they consume more cards;
    then sets. Not optimal, but good enough for a simple opponent.
    """
    remaining = list(hand)
    melds = []

    def longest_run():
        best = None
        for suit in SUITS:
            suited = sorted(
                (c for c in remaining if c.suit == suit),
                key=lambda c: RANK_INDEX[c.rank],
            )
            chain = []
            for card in suited:
                if chain and RANK_INDEX[card.rank] == RANK_INDEX[chain[-1].rank] + 1:
                    chain.append(card)
                else:
                    chain = [card]
                if len(chain) >= 3 and (best is None or len(chain) > len(best)):
                    best = list(chain)
        return best

    while (run := longest_run()) is not None:
        melds.append(run)
        for card in run:
            remaining.remove(card)

    for rank in RANKS:
        group = [c for c in remaining if c.rank == rank]
        if len(group) >= 3:
            melds.append(group)
            for card in group:
                remaining.remove(card)

    return melds


def meld_with_discard(discard_card, hand):
    """Find 2+ hand cards that form a valid new meld with the taken discard.

    Returns the hand cards (without the discard) or None. Prefers the run
    over the set only in the sense that sets are checked first purely for
    simplicity; either answer legalises taking the discard.
    """
    same_rank = [c for c in hand if c.rank == discard_card.rank]
    if len(same_rank) >= 2:
        return same_rank[:3]  # a set of up to 4 (discard + 3)

    idx = RANK_INDEX[discard_card.rank]
    suited = {
        RANK_INDEX[c.rank]: c
        for c in hand
        if c.suit == discard_card.suit
    }
    # Walk outward from the discard's rank to the longest consecutive chain.
    lo = idx
    while lo - 1 in suited:
        lo -= 1
    hi = idx
    while hi + 1 in suited:
        hi += 1
    if hi - lo + 1 >= 3:
        return [suited[i] for i in range(lo, hi + 1) if i != idx]
    return None


def selftest() -> None:
    def pc(suit, rank):
        return PokerCard(suit, rank, RANK_NAMES[rank])

    deck = make_deck_cards()
    assert len(deck) == 52
    assert len({c.name for c in deck}) == 52

    assert card_points(pc("Hearts", "A")) == 1
    assert card_points(pc("Hearts", "7")) == 7
    assert card_points(pc("Hearts", "10")) == 10
    assert card_points(pc("Hearts", "K")) == 10
    assert hand_points([pc("Hearts", "A"), pc("Clubs", "Q")]) == 11

    assert is_run([pc("Hearts", "A"), pc("Hearts", "2"), pc("Hearts", "3")])
    assert not is_run([pc("Hearts", "Q"), pc("Hearts", "K"), pc("Hearts", "A")])  # aces low
    assert not is_run([pc("Hearts", "4"), pc("Clubs", "5"), pc("Hearts", "6")])  # mixed suit
    assert not is_run([pc("Hearts", "4"), pc("Hearts", "5")])  # too short
    assert is_run([pc("Spades", "9"), pc("Spades", "10"), pc("Spades", "J"), pc("Spades", "Q")])

    assert is_set([pc("Hearts", "9"), pc("Clubs", "9"), pc("Spades", "9")])
    assert is_set([pc(s, "9") for s in SUITS])
    assert not is_set([pc("Hearts", "9"), pc("Clubs", "9")])
    assert not is_set([pc("Hearts", "9"), pc("Clubs", "9"), pc("Spades", "8")])

    hand = [
        pc("Hearts", "5"), pc("Hearts", "6"), pc("Hearts", "7"),
        pc("Clubs", "2"), pc("Spades", "2"), pc("Diamonds", "2"),
        pc("Clubs", "K"),
    ]
    melds = find_melds(hand)
    assert len(melds) == 2
    assert sorted(len(m) for m in melds) == [3, 3]

    # Discard completes a set.
    got = meld_with_discard(pc("Hearts", "8"), [pc("Clubs", "8"), pc("Spades", "8"), pc("Clubs", "K")])
    assert got is not None and is_valid_meld(got + [pc("Hearts", "8")])
    # Discard completes a run through the middle.
    got = meld_with_discard(pc("Hearts", "8"), [pc("Hearts", "7"), pc("Hearts", "9"), pc("Clubs", "K")])
    assert got is not None and is_valid_meld(got + [pc("Hearts", "8")])
    # No meld possible.
    assert meld_with_discard(pc("Hearts", "8"), [pc("Clubs", "8"), pc("Hearts", "2")]) is None

    print("all self-tests passed")


if __name__ == "__main__":
    selftest()
