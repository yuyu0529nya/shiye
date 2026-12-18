"""Replay a later archive with identical weights, changing only the event window."""
import sys
import history_io
import candidates
import report

if __name__ == "__main__":
    history_io.H21 = report.H21 = 1732716000
    history_io.H22 = report.H22 = 1732720142
    if sys.argv[1]=="report":
        report.run(expected=6167)
    else:
        candidates.main(sys.argv[1])
