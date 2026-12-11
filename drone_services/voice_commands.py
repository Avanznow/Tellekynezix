"""Fixed vocabulary for Tello voice control.

Recognised with the same Windows recognizer as the NAO simulation
(robot_services/recognize_voice.ps1); each phrase maps to one manual-control action.
"""

COMMANDS = {
    "connect": ("connect", "connect"),
    "take off": ("takeoff", "takeoff"),
    "land": ("land", "land"),
    "move up": ("move", "up"),
    "move down": ("move", "down"),
    "move forward": ("move", "forward"),
    "move backward": ("move", "backward"),
    "move left": ("move", "left"),
    "move right": ("move", "right"),
    "turn left": ("move", "turn_left"),
    "turn right": ("move", "turn_right"),
    "flip forward": ("move", "flip_forward"),
    "flip back": ("move", "flip_back"),
    "flip left": ("move", "flip_left"),
    "flip right": ("move", "flip_right"),
    "go home": ("move", "go_home"),
    "stop": ("stop", None),
}

PHRASES = tuple(COMMANDS)


def resolve_command(phrase):
    """Return (kind, action) for an exact normalized phrase, or None when unrecognized."""
    if not isinstance(phrase, str):
        return None
    return COMMANDS.get(" ".join(phrase.casefold().split()))
