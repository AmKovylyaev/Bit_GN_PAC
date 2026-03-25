from pathlib import Path

from bitgn_agent.evaluation.runner import run_fake_episode


if __name__ == "__main__":
    log_path = Path("logs/episodes/latest.jsonl")
    final_response, step_count = run_fake_episode(log_path)
    print("Final response:")
    print(final_response)
    print(f"\nSteps: {step_count}")
    print(f"Trace: {log_path}")
