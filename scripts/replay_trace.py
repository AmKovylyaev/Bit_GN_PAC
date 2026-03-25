import sys

from bitgn_agent.observability.replay import read_trace


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/replay_trace.py <path-to-jsonl>")
    rows = read_trace(sys.argv[1])
    for row in rows:
        print(f"[{row['phase']}] step={row['step_index']} payload={row['payload']}")
