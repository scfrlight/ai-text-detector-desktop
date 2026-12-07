"""Entry point for the desktop app (also the PyInstaller entry script).

  ai-text-detector.exe              start the GUI
  ai-text-detector.exe --selftest   headless check that the package, weights and parsers load
"""
import sys


def selftest() -> int:
    import os

    if sys.stdout is None:  # windowed (console=False) build
        sys.stdout = open(os.devnull, "w")
    from aitd import detectors
    from aitd.analyzer import Analyzer

    reg = detectors.load_all()
    r = Analyzer(enabled=("stylometry",)).analyze("Toto je krátky test. " * 60)
    print("detectors:", sorted(reg), "P(AI)=%.3f" % r.prob_ai, "lang=" + r.lang)
    return 0 if r.lang == "sk" and len(reg) >= 5 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    from aitd.ui.main_window import run

    sys.exit(run())
