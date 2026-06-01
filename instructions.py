"""Print the morning routine commands with dates filled in.

  python instructions.py            # uses today
  python instructions.py 2026-05-30 # pretend "today" is this date
"""
import datetime
import sys


def print_instructions(today=None):
    today = datetime.date.fromisoformat(today) if today else datetime.date.today()
    yesterday = today - datetime.timedelta(days=1)
    t, y = today.isoformat(), yesterday.isoformat()
    print(f"\nMorning routine for {t}:\n")
    print(f"  1. Review yesterday's P&L:")
    print(f"     python review.py {y} --from-log\n")
    print(f"  2. Predict + log today:")
    print(f"     python predict.py {t} --log\n")
    print(f"  3. Today's plays:")
    print(f"     python review.py {t} --plays\n")


if __name__ == "__main__":
    print_instructions(sys.argv[1] if len(sys.argv) > 1 else None)
