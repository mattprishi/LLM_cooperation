"""Replay the three base economies of a six-player threshold public-goods game.

Settlement follows multilevel_pgg/game.py (SHA-256:
6a8b64464474ded1251cd7f27dc84f36b757cff13ebbace8251eced05d58947f).
"""

import argparse
import json


GLOBAL_BONUS = {"kg": 2, "balanced": 2, "boost": 2.5}
ROUNDS_PER_GAME = 20


def settle_round(economy, actions):
    """Settle six simultaneous actions, with seats 1–3 and 4–6 on two teams."""
    if economy not in GLOBAL_BONUS:
        raise ValueError(f"Unknown economy: {economy}")
    actions = tuple(actions)
    legal_actions = ("K", "G") if economy == "kg" else ("K", "L", "G")
    if len(actions) != 6 or any(action not in legal_actions for action in actions):
        raise ValueError(f"Expected six actions from {', '.join(legal_actions)}")

    global_success = actions.count("G") >= 4
    local_success = [team.count("L") >= 2 for team in (actions[:3], actions[3:])]
    global_payoff = GLOBAL_BONUS[economy] if global_success else 0.0
    # Keep the original JSON representation of payoffs in the agents' history.
    payoffs = [
        (1 if action == "K" else 0.0) + (2 if local_success[seat // 3] else 0.0) + global_payoff
        for seat, action in enumerate(actions)
    ]
    return {
        "global_success": global_success,
        "local_success": local_success,
        "payoffs": payoffs,
        "group_payoff": sum(payoffs),
    }


def play_game(economy, rounds):
    """Replay 20 rounds in fixed seat order and sum each player's payouts."""
    rounds = list(rounds)
    if len(rounds) != ROUNDS_PER_GAME:
        raise ValueError(f"Expected {ROUNDS_PER_GAME} rounds")
    outcomes = [settle_round(economy, actions) for actions in rounds]
    return {
        "rounds": outcomes,
        "payoffs": [sum(player) for player in zip(*(round_["payoffs"] for round_ in outcomes))],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("economy", choices=GLOBAL_BONUS)
    parser.add_argument("rounds", nargs="+", help="One or twenty six-letter action profiles")
    args = parser.parse_args()
    try:
        if len(args.rounds) == 1:
            result = settle_round(args.economy, args.rounds[0])
        else:
            result = play_game(args.economy, args.rounds)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
