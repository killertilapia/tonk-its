"""Tong-its — Filipino three-player rummy (rules: https://www.pagat.com/rummy/tong-its.html).

One human vs two AI opponents, single hand, built on pyCardDeck.

Usage:
    uv run tongits.py               interactive game
    uv run tongits.py --auto        AI plays the human seat (smoke run)
    uv run tongits.py --seed N      reproducible shuffle
    uv run tongits.py --selftest    run helper self-tests
"""

import random
import sys
from dataclasses import dataclass, field

from pyCardDeck import Deck

from helper import (
    RANK_INDEX,
    card_points,
    find_melds,
    hand_points,
    is_valid_meld,
    make_deck_cards,
    meld_with_discard,
    selftest,
    sort_key,
)

AI_DRAW_THRESHOLD = 5       # AI calls Draw at or below this many points
AI_CHALLENGE_THRESHOLD = 8  # AI challenges a Draw at or below this

TONGITS = "tongits"
DRAW = "draw"
STOCK_EMPTY = "stock empty"


@dataclass
class Meld:
    kind: str  # "set" | "run"
    cards: list
    owner: int
    secret: bool = False  # face-down four of a kind; not extendable

    def can_extend(self, card) -> bool:
        if self.secret:
            return False
        if self.kind == "set":
            return len(self.cards) < 4 and card.rank == self.cards[0].rank
        indices = [RANK_INDEX[c.rank] for c in self.cards]
        return card.suit == self.cards[0].suit and RANK_INDEX[card.rank] in (
            min(indices) - 1,
            max(indices) + 1,
        )

    def add(self, card) -> None:
        self.cards.append(card)
        if self.kind == "run":
            self.cards.sort(key=lambda c: RANK_INDEX[c.rank])

    def describe(self, reveal: bool = False) -> str:
        if self.secret and not reveal:
            return "SECRET (4 cards)"
        return ", ".join(str(c) for c in self.cards)


@dataclass
class Player:
    name: str
    is_human: bool
    hand: list = field(default_factory=list)
    opened: bool = False
    # Set when an opponent lays off on one of this player's melds; blocks the
    # next Draw call and is cleared at the end of this player's own turn.
    draw_blocked: bool = False

    def sort_hand(self) -> None:
        self.hand.sort(key=sort_key)

    def points(self) -> int:
        return hand_points(self.hand)


class Game:
    def __init__(self, auto: bool = False):
        self.auto = auto
        self.players = [
            Player("You", is_human=not auto),
            Player("AI-1", is_human=False),
            Player("AI-2", is_human=False),
        ]
        self.melds: list[Meld] = []
        self.winner: Player | None = None
        self.win_type: str | None = None
        self.draw_challenged = False
        self.draw_losers: list[Player] | None = None

    # ---------------------------------------------------------------- setup

    def setup(self) -> None:
        cards = make_deck_cards()
        random.shuffle(cards)  # seedable, unlike Deck.shuffle
        self.discard_deck = Deck(reshuffle=False, name="Discard")
        self.stock = Deck(cards=cards, reshuffle=False, name="Stock",
                          discard=self.discard_deck)
        # Human is the dealer: 13 cards and a no-draw first turn.
        for i, player in enumerate(self.players):
            for _ in range(13 if i == 0 else 12):
                player.hand.append(self.stock.draw())
            player.sort_hand()

    # ------------------------------------------------------------ main loop

    def play(self) -> None:
        turn = 0
        first_turn = True
        while self.winner is None:
            player = self.players[turn % 3]
            self.take_turn(player, dealer_first=first_turn)
            first_turn = False
            self._check_invariants()
            if self.winner is None and self.stock.empty:
                # The player who drew the last card has finished their turn.
                self.win_type = STOCK_EMPTY
                self.winner = self.showdown_stock_empty()
            turn += 1
        self.report()

    def take_turn(self, player: Player, dealer_first: bool) -> None:
        say = self._say
        say(f"\n--- {player.name}'s turn "
            f"(stock: {self.stock.cards_left}, discard: {self.discard_deck.cards_left}) ---")

        # 1. Draw-call window (not on the dealer's opening turn).
        if (not dealer_first and player.opened and not player.draw_blocked
                and self._decide(player, "draw_call")):
            say(f"{player.name} calls DRAW!")
            self.resolve_draw_call(player)
            return

        # 2. Draw phase (the dealer starts with 13 cards and skips it).
        if not dealer_first:
            self.draw_phase(player)
            if self.winner:
                return

        # 3. Meld / lay-off phase.
        self.meld_phase(player)
        if self._tongits_if_empty(player):
            return

        # 4. Discard.
        card = self._decide(player, "discard")
        player.hand.remove(card)
        self.stock.discard(card)
        say(f"{player.name} discards {card}.")
        self._tongits_if_empty(player)

        player.draw_blocked = False

    def draw_phase(self, player: Player) -> None:
        top = None if self.discard_deck.empty else self.discard_deck.show_top(1)[0]
        take = None
        if top is not None:
            take = self._decide(player, "take_discard", top=top)
        if take:
            # `take` is the 2+ hand cards melding with the discard, validated
            # before the card leaves the pile so nothing needs undoing.
            card = self.discard_deck.draw()
            for c in take:
                player.hand.remove(c)
            meld_cards = sorted(take + [card], key=sort_key)
            kind = "set" if meld_cards[0].rank == meld_cards[-1].rank else "run"
            self.melds.append(Meld(kind, meld_cards, self.players.index(player)))
            player.opened = True
            self._say(f"{player.name} takes {card} from the discard pile and melds: "
                      f"{self.melds[-1].describe()}")
        else:
            card = self.stock.draw()
            player.hand.append(card)
            player.sort_hand()
            self._say(f"{player.name} draws from the stock."
                      + (f" ({card})" if player.is_human else ""))

    def meld_phase(self, player: Player) -> None:
        while True:
            action = self._decide(player, "meld_action")
            if action is None:
                return
            kind, payload = action
            me = self.players.index(player)
            if kind == "expose":
                for c in payload:
                    player.hand.remove(c)
                meld_kind = "set" if payload[0].rank == payload[-1].rank else "run"
                self.melds.append(Meld(meld_kind, sorted(payload, key=sort_key), me))
                player.opened = True
                self._say(f"{player.name} exposes: {self.melds[-1].describe()}")
            elif kind == "secret":
                for c in payload:
                    player.hand.remove(c)
                self.melds.append(Meld("set", list(payload), me, secret=True))
                player.opened = True  # a secret meld counts as opening
                self._say(f"{player.name} lays a SECRET meld face down.")
            elif kind == "layoff":
                card, meld = payload
                player.hand.remove(card)
                meld.add(card)
                owner = self.players[meld.owner]
                if owner is not player:
                    owner.draw_blocked = True
                self._say(f"{player.name} lays off {card} onto "
                          f"{owner.name}'s meld ({meld.describe()}).")
            if not player.hand:
                return

    # -------------------------------------------------------------- endings

    def _tongits_if_empty(self, player: Player) -> bool:
        # Emptying the hand — including by discarding the last card — is tongits.
        if not player.hand:
            self._say(f"\n{player.name} calls TONGITS!")
            self.winner = player
            self.win_type = TONGITS
            return True
        return False

    def resolve_draw_call(self, caller: Player) -> None:
        challengers = []
        for player in self.players:
            if player is caller:
                continue
            if not player.opened:
                self._say(f"{player.name} has not opened and must fold (burned).")
                continue
            if self._decide(player, "challenge", caller=caller):
                self._say(f"{player.name} challenges!")
                challengers.append(player)
            else:
                self._say(f"{player.name} folds.")

        self.win_type = DRAW
        self.draw_challenged = bool(challengers)
        if not challengers:
            self.winner = caller
            return
        participants = [caller] + challengers
        for p in participants:
            self._say(f"  {p.name}: {p.points()} points")
        # Lowest total wins; the caller loses all ties, and tied challengers
        # resolve to the earliest in turn order after the caller.
        challenger_best = min(c.points() for c in challengers)
        if challenger_best <= caller.points():
            self.winner = next(c for c in challengers if c.points() == challenger_best)
        else:
            self.winner = caller
        self.draw_losers = [p for p in participants if p is not self.winner]

    def showdown_stock_empty(self) -> Player:
        opened = [p for p in self.players if p.opened]
        candidates = opened or self.players  # pathological: nobody opened
        best = min(p.points() for p in candidates)
        # Tie rule: earliest in turn order after the dealer wins.
        return next(p for p in candidates if p.points() == best)

    # -------------------------------------------------------------- scoring

    def compute_payouts(self) -> dict[str, int]:
        winner = self.winner
        aces = sum(1 for c in winner.hand if c.rank == "A")
        aces += sum(
            1 for m in self.melds if m.owner == self.players.index(winner)
            for c in m.cards if c.rank == "A"
        )
        secrets = sum(
            1 for m in self.melds
            if m.secret and m.owner == self.players.index(winner)
        )
        payouts = {}
        for loser in self.players:
            if loser is winner:
                continue
            chips = 1 + aces + 3 * secrets
            if not loser.opened:
                chips += 1  # burned
            if self.win_type == TONGITS:
                chips += 3
            if (self.win_type == DRAW and self.draw_challenged
                    and self.draw_losers and loser in self.draw_losers):
                chips += 3
            payouts[loser.name] = chips
        return payouts

    def report(self) -> None:
        print(f"\n{'=' * 50}")
        print(f"Hand over — {self.win_type.upper()}. Winner: {self.winner.name}")
        print(f"{'=' * 50}")
        for player in self.players:
            status = "opened" if player.opened else "BURNED"
            cards = ", ".join(str(c) for c in player.hand) or "(empty)"
            print(f"{player.name} ({status}, {player.points()} pts): {cards}")
        secrets = [m for m in self.melds if m.secret]
        for m in secrets:
            print(f"Secret meld revealed — {self.players[m.owner].name}: "
                  f"{m.describe(reveal=True)}")
        print("\nChip payouts to the winner:")
        for name, chips in self.compute_payouts().items():
            print(f"  {name} pays {chips} chip{'s' if chips != 1 else ''}")

    # ------------------------------------------------------------- dispatch

    def _decide(self, player: Player, decision: str, **kw):
        fn = HUMAN_DECISIONS[decision] if player.is_human else AI_DECISIONS[decision]
        return fn(self, player, **kw)

    def _say(self, msg: str) -> None:
        print(msg)

    def _check_invariants(self) -> None:
        total = (self.stock.cards_left + self.discard_deck.cards_left
                 + sum(len(p.hand) for p in self.players)
                 + sum(len(m.cards) for m in self.melds))
        assert total == 52, f"card count broke: {total}"


# ------------------------------------------------------------------ human UI

def render_table(game: Game, viewer: Player) -> None:
    top = "empty" if game.discard_deck.empty else str(game.discard_deck.show_top(1)[0])
    print(f"\nStock: {game.stock.cards_left} cards | Discard top: {top}")
    for i, player in enumerate(game.players):
        if player is viewer:
            continue
        status = "OPENED" if player.opened else "not opened"
        print(f"{player.name}: {len(player.hand)} cards, {status}")
    if game.melds:
        print("Table melds:")
        for i, meld in enumerate(game.melds):
            print(f"  [{i}] {game.players[meld.owner].name}: {meld.describe()}")
    print("Your hand:")
    for i, card in enumerate(viewer.hand):
        print(f"  {i:2}: {card}")
    print(f"(unmelded points if the hand ended now: {viewer.points()})")


def prompt_choice(prompt: str, options: list[str]) -> int:
    while True:
        print(prompt)
        for i, option in enumerate(options):
            print(f"  {i}: {option}")
        raw = input("> ").strip()
        if raw.isdigit() and int(raw) < len(options):
            return int(raw)
        print("Invalid choice, try again.")


def prompt_card_indices(player: Player, prompt: str) -> list | None:
    """Space/comma-separated hand indices; blank or 'q' cancels."""
    while True:
        raw = input(f"{prompt} (indices, or q to cancel) > ").strip().lower()
        if raw in ("", "q"):
            return None
        parts = raw.replace(",", " ").split()
        if not all(p.isdigit() and int(p) < len(player.hand) for p in parts):
            print("Invalid indices, try again.")
            continue
        indices = sorted({int(p) for p in parts})
        return [player.hand[i] for i in indices]


def human_draw_call(game: Game, player: Player) -> bool:
    render_table(game, player)
    return prompt_choice(
        f"You may call Draw ({player.points()} unmelded points). Call it?",
        ["No", "Yes — call Draw"],
    ) == 1


def human_take_discard(game: Game, player: Player, top) -> list | None:
    render_table(game, player)
    can_meld = meld_with_discard(top, player.hand) is not None
    options = ["Draw from stock"]
    if can_meld:
        options.append(f"Take {top} from discard (must meld it now)")
    if prompt_choice("Draw phase:", options) == 0 or not can_meld:
        return None
    while True:
        chosen = prompt_card_indices(player, f"Cards to meld with {top}")
        if chosen is None:
            return None  # back to drawing from stock
        if len(chosen) >= 2 and is_valid_meld(chosen + [top]):
            return chosen
        print("Those cards don't form a valid meld with the discard.")


def human_meld_action(game: Game, player: Player):
    render_table(game, player)
    choice = prompt_choice(
        "Meld phase:",
        ["Done (go to discard)", "Expose a meld", "Lay a secret meld (4 of a kind)",
         "Lay off a card onto a table meld"],
    )
    if choice == 0:
        return None
    if choice == 1:
        chosen = prompt_card_indices(player, "Cards for the meld")
        if chosen and is_valid_meld(chosen):
            return ("expose", chosen)
        if chosen is not None:
            print("Not a valid meld.")
        return human_meld_action(game, player)
    if choice == 2:
        chosen = prompt_card_indices(player, "The 4 same-rank cards")
        if chosen and len(chosen) == 4 and len({c.rank for c in chosen}) == 1:
            return ("secret", chosen)
        if chosen is not None:
            print("A secret meld must be exactly 4 cards of the same rank.")
        return human_meld_action(game, player)
    if not player.opened:
        print("You must open (expose a meld) before laying off.")
        return human_meld_action(game, player)
    chosen = prompt_card_indices(player, "The single card to lay off")
    if chosen is None or len(chosen) != 1:
        return human_meld_action(game, player)
    card = chosen[0]
    targets = [m for m in game.melds if m.can_extend(card)]
    if not targets:
        print(f"{card} does not fit any table meld.")
        return human_meld_action(game, player)
    idx = prompt_choice(
        f"Lay {card} onto which meld?",
        [f"{game.players[m.owner].name}: {m.describe()}" for m in targets],
    )
    return ("layoff", (card, targets[idx]))


def human_discard(game: Game, player: Player):
    render_table(game, player)
    while True:
        chosen = prompt_card_indices(player, "Card to discard")
        if chosen and len(chosen) == 1:
            return chosen[0]
        print("Pick exactly one card.")


def human_challenge(game: Game, player: Player, caller: Player) -> bool:
    render_table(game, player)
    return prompt_choice(
        f"{caller.name} called Draw. You have {player.points()} unmelded points.",
        ["Fold", "Challenge"],
    ) == 1


HUMAN_DECISIONS = {
    "draw_call": human_draw_call,
    "take_discard": human_take_discard,
    "meld_action": human_meld_action,
    "discard": human_discard,
    "challenge": human_challenge,
}


# ------------------------------------------------------------------ AI policy

def ai_draw_call(game: Game, player: Player) -> bool:
    return player.points() <= AI_DRAW_THRESHOLD


def ai_take_discard(game: Game, player: Player, top) -> list | None:
    return meld_with_discard(top, player.hand)


def ai_meld_action(game: Game, player: Player):
    # Secret meld first: worth 3 chips, strictly better than an open set.
    for rank in {c.rank for c in player.hand}:
        group = [c for c in player.hand if c.rank == rank]
        if len(group) == 4:
            return ("secret", group)
    melds = find_melds(player.hand)
    if melds:
        return ("expose", melds[0])
    if player.opened:
        for card in player.hand:
            for meld in game.melds:
                if meld.can_extend(card):
                    return ("layoff", (card, meld))
    return None


def ai_discard(game: Game, player: Player):
    def is_live(card) -> bool:
        others = [c for c in player.hand if c is not card]
        return any(c.rank == card.rank for c in others) or any(
            c.suit == card.suit
            and abs(RANK_INDEX[c.rank] - RANK_INDEX[card.rank]) <= 1
            for c in others
        )

    dead = [c for c in player.hand if not is_live(c)]
    pool = dead or player.hand
    return max(pool, key=card_points)


def ai_challenge(game: Game, player: Player, caller: Player) -> bool:
    return player.points() <= AI_CHALLENGE_THRESHOLD


AI_DECISIONS = {
    "draw_call": ai_draw_call,
    "take_discard": ai_take_discard,
    "meld_action": ai_meld_action,
    "discard": ai_discard,
    "challenge": ai_challenge,
}


# ----------------------------------------------------------------------- main

def main() -> None:
    args = sys.argv[1:]
    if "--selftest" in args:
        selftest()
        return
    if "--seed" in args:
        random.seed(int(args[args.index("--seed") + 1]))
    game = Game(auto="--auto" in args)
    game.setup()
    game.play()


if __name__ == "__main__":
    main()
