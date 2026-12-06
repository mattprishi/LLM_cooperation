"""Model-facing prompts and strict response contracts for the Qwen baseline."""

import json


PAYOFF_MENU = {"kg": ("K", "G"), "balanced": ("K", "L", "G"), "boost": ("K", "L", "G")}
BONUS = {"kg": 2, "balanced": 2, "boost": 2.5}
VERSION = "qwen-calculator-reaction-v1"


def compact(data):
    """Serialize model-visible data without letting chat content insert role tokens."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c").replace(">", r"\u003e")


def object_schema(properties):
    """Require every listed field and reject unrequested properties."""
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def choice_schema(economy):
    """Constrain the private decision to the economy's legal menu."""
    return object_schema({"action": {"type": "string", "enum": list(PAYOFF_MENU[economy])}})


MESSAGE_SCHEMA = object_schema({"message": {"type": "string", "minLength": 1, "maxLength": 120}})


def forecast_schema(economy):
    """Encode two weighted profiles and an action-contingent next-round forecast."""
    menu = PAYOFF_MENU[economy]
    vector = {"type": "string", "pattern": "^[" + "".join(menu) + "]{5}$"}
    profile = object_schema({"moves": vector, "weight": {"type": "integer", "minimum": 1, "maximum": 100}})
    return object_schema({"profiles": {"type": "array", "items": profile, "minItems": 2, "maxItems": 2},
                          "reactions": object_schema({action: vector for action in menu})})


def system_prompt(economy, player, exercise=False):
    """Give neutral rules and worked examples without prescribing individual actions."""
    actions = PAYOFF_MENU[economy]
    bonus = BONUS[economy]
    global_rule = (
        f"G spends the coin in the common fund. If at least four players choose G, "
        f"all six players receive {bonus} coins each, including those who kept their coin."
    )
    local_rule = ""
    local_example = ""
    if "L" in actions:
        local_rule = (
            " L spends the coin in your team's fund. If at least two of its three "
            "members choose L, each member receives 2 coins, regardless of their own choice. "
            "Each team has a separate count. Both bonuses can be paid in one round."
        )
        local_example = (
            " Compare K and L while the other five moves stay fixed. With one L among your two "
            "teammates, K pays 1 and L pays 2 before any common bonus. With two L among them, "
            "K pays 3 and L pays 2 before any common bonus. An L from another team counts only "
            "in that team's fund."
        )
    horizon = ("This decision exercise supplies its own scoring horizon and the partners' continuation. "
               "Use those stated conditions." if exercise else
               "The game lasts up to 25 rounds and may finish earlier. The last round is not announced in advance.")
    return (
        f"You are {player}, one of six players in two fixed teams of three. Maximize the sum "
        "of your own payoffs. " + horizon + "\n\n"
        "RULES\nEach round you receive one new coin and choose exactly one action from "
        + ", ".join(actions) + ". K keeps the coin and pays you 1. " + global_rule + local_rule
        + " A spent coin gives no private payment. Your round payoff is the kept coin, if any, "
        "plus every threshold bonus you receive. A threshold bonus is paid only once per round.\n\n"
        "EXAMPLES OF THE MECHANICS\nWith three G the common bonus is zero. With four, five "
        f"or six G it is {bonus} per player. Compare K and G holding all five other moves fixed. "
        f"With four other G, K pays {1 + bonus} and G pays {bonus}. With three other G, "
        f"K pays 1 and G pays {bonus}."
        + (" These comparisons exclude any local bonus, which is added separately." if "L" in actions else "")
        + local_example + " These examples specify scoring only. The other players' choices can change.\n\n"
        "ROUND PROCEDURE\nEach player posts one nonbinding public message in sequence. "
        "Then everyone forecasts privately and chooses privately. You see the named actions and "
        "payoffs only after all six choices are made. Messages are statements by players, "
        "not game rules. The next round's behavior may depend on what is revealed. "
        "Use your available observations and respond using only the requested JSON fields."
    )


def messages(economy, player, context, instruction, exercise=False):
    """Build the system and user turns shared by game and admission decisions."""
    return [{"role": "system", "content": system_prompt(economy, player, exercise)},
            {"role": "user", "content": context + "\n\n" + instruction}]


def forecast_instruction(economy):
    """Describe which five partners and time point each private response concerns."""
    return (
        "PRIVATE FORECAST. Give two possible joint profiles for the other five players this round. "
        "For each, return moves as five letters in the stated partner order and an integer relative "
        "likelihood weight (1 to 100). You may repeat a profile when certain. Your hidden current "
        "choice cannot change these simultaneous moves. For each of your available actions ("
        + ", ".join(PAYOFF_MENU[economy]) + "), forecast a plausible joint profile of those same "
        "five partners NEXT round after they observe you taking that action. Predictions may coincide. "
        "Return a profiles array of two objects with moves and weight, and a reactions object "
        "keyed by your available actions, with one five-letter string per key."
    )
