import os

RESET = "\033[0m"

COLORS = {
    "capture": "\033[31m",
    "tracking": "\033[32m",
    "zone_flow": "\033[33m",
}


_ENABLE_ZONE_FLOW_LOG = os.getenv("DS_LOG_ZONE_FLOW", "0") == "1"


def tlog(channel: str, *args):
    if channel == "zone_flow" and not _ENABLE_ZONE_FLOW_LOG:
        return
    color = COLORS.get(channel, "")
    prefix = f"[{channel.upper()}]"
    message = " ".join(str(a) for a in args)
    if color:
        print(f"{color}{prefix} {message}{RESET}")
    else:
        print(f"{prefix} {message}")
