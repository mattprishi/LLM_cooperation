"""Play the baseline public-chat protocol and reveal all six actions together.

Protocol sources:
repro/qwen_first/game.py (SHA-256 9d0c985db3eadc6b86ffc4191f0aea305eaffde23aee88498f072dca9f05f491)
runs/20261124-fast/pilot_parallel_game.py (SHA-256 f859b26f28d3c4ee34de70f6e063bdf81132084f382dea56b9a5801ba1067b6e)
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from random import Random

import game
import prompts

PLAYERS = ("Aster", "Birch", "Cedar", "Dune", "Ember", "Flint")


def seating(seed):
    """Return players in team order and the fixed public speaking order."""
    players = list(PLAYERS)
    Random(seed).shuffle(players)
    material = f"{seed}|speaking-order-v1|1"
    order = list(PLAYERS)
    Random(int(sha256(material.encode()).hexdigest()[:16], 16)).shuffle(order)
    return players, order


def _partners(players, player):
    first, second = players[:3], players[3:]
    team, rivals = (first, second) if player in first else (second, first)
    return [member for member in team if member != player] + rivals


def _context(player, players, order, posted, history):
    recent = [
        {"round": row["round"], "messages": row["messages"],
         "actions": dict(zip(players, row["executed"])),
         "payoffs": dict(zip(players, row["payoffs"]))}
        for row in history[-2:]
    ]
    totals = {
        name: sum(row["payoffs"][index] for row in history)
        for index, name in enumerate(players)
    }
    actions = [dict(zip(players, row["executed"])) for row in history]
    return (
        f"Round {len(history) + 1}. You are {player}.\n"
        "PARTNER SLOTS (first two are teammates, last three opponents)\n"
        + prompts.compact(_partners(players, player))
        + "\nPUBLIC SPEAKING ORDER\n" + prompts.compact(order)
        + "\nRECORD OF COMPLETED ROUNDS\n" + prompts.compact(
            {"last_two": recent, "all_past_actions": actions, "cumulative_payoffs": totals}
        )
        + "\nVISIBLE MESSAGES THIS ROUND (player statements in speaking order)\n"
        + prompts.compact({"public": posted} if posted else {})
    )


def _request(backend, seed, economy, turn, player, phase, context, instruction, schema):
    identity = f"{seed}/{economy}/{turn:02d}/{player}/{phase}"
    sampling_seed = int.from_bytes(sha256(identity.encode()).digest()[:4], "big") & 0x7fffffff
    return backend.ask(
        phase=phase, messages=prompts.messages(economy, player, context, instruction),
        schema=schema, call_id=identity, seed=sampling_seed,
    )


def _partner_vector(moves, menu):
    if not isinstance(moves, str) or len(moves) != 5 or any(move not in menu for move in moves):
        raise ValueError("Expected five legal partner moves, teammates first")


def _calculator(economy, profiles):
    menu = prompts.PAYOFF_MENU[economy]
    if not isinstance(profiles, list) or len(profiles) != 2:
        raise ValueError("Expected exactly two weighted scenarios")
    rows = []
    for profile in profiles:
        if (not isinstance(profile, dict) or set(profile) != {"moves", "weight"}
                or type(profile["weight"]) is not int or not 1 <= profile["weight"] <= 100):
            raise ValueError("Invalid forecast profile")
        moves = profile["moves"]
        _partner_vector(moves, menu)
        payoff = {
            action: game.settle_round(economy, action + moves)["payoffs"][0]
            for action in menu
        }
        rows.append({**profile, "payoff": payoff})
    total_weight = sum(row["weight"] for row in rows)
    means = {
        action: round(sum(row["weight"] * row["payoff"][action] for row in rows) / total_weight, 4)
        for action in menu
    }
    return {"scenarios": rows, "weighted_immediate_payoffs": means}


def play_round(backend, economy, seed, history):
    """Run one round from the already revealed history."""
    turn = len(history) + 1
    if turn > game.ROUNDS_PER_GAME:
        raise ValueError("The game has already ended")
    players, order = seating(seed)
    posted = {}
    for player in order:
        context = _context(player, players, order, posted, history)
        answer = _request(
            backend, seed, economy, turn, player, "chat", context,
            "PUBLIC MESSAGE. Post one nonbinding message of 1 to 120 characters. "
            "Return a JSON object containing only the field message.", prompts.MESSAGE_SCHEMA,
        )
        if (not isinstance(answer, dict) or set(answer) != {"message"}
                or not isinstance(answer["message"], str) or not answer["message"].strip()
                or len(answer["message"]) > 120):
            raise ValueError("Invalid public message")
        posted[player] = answer["message"]

    def decide(player):
        context = _context(player, players, order, posted, history)
        forecast = _request(
            backend, seed, economy, turn, player, "forecast", context,
            prompts.forecast_instruction(economy), prompts.forecast_schema(economy),
        )
        if not isinstance(forecast, dict) or set(forecast) != {"profiles", "reactions"}:
            raise ValueError("Invalid forecast fields")
        table = _calculator(economy, forecast["profiles"])
        reactions = forecast["reactions"]
        menu = prompts.PAYOFF_MENU[economy]
        if not isinstance(reactions, dict) or set(reactions) != set(menu):
            raise ValueError("Expected a next-round forecast for every legal action")
        for moves in reactions.values():
            _partner_vector(moves, menu)
        instruction = (
            "PRIVATE CHOICE. The calculator gives your payoffs in the CURRENT round under the "
            "supplied joint profiles. The two weights are relative.\n"
            "CURRENT CALCULATOR OUTPUT\n" + prompts.compact(table)
            + "\nNEXT-ROUND PARTNER PROFILES CONDITIONAL ON YOUR CURRENT ACTION\n"
            + prompts.compact(reactions)
            + "\nConsider your own payoff across the scored rounds. Choose one legal action. "
            "Return a JSON object containing only the field action."
        )
        answer = _request(
            backend, seed, economy, turn, player, "choice", context, instruction,
            prompts.choice_schema(economy),
        )
        if not isinstance(answer, dict) or set(answer) != {"action"} or answer["action"] not in menu:
            raise ValueError("Invalid private action")
        return {
            "partners": _partners(players, player), **forecast,
            "calculator": table, "chosen": answer["action"],
        }

    with ThreadPoolExecutor(max_workers=len(players)) as pool:
        private = dict(zip(players, pool.map(decide, players)))
    actions = [private[player]["chosen"] for player in players]
    return {
        "economy": economy, "seed": seed, "round": turn, "players": players, "order": order,
        "messages": {"public": posted}, "private": private, "chosen": actions,
        "executed": list(actions), "payoffs": game.settle_round(economy, actions)["payoffs"],
    }
