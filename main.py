"""HastaVak application entry point."""

import sys
import os

# Ensure the project root is on the path so the ui/vision/gesture packages
# can be imported regardless of the working directory.
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tkinter as tk
from ui.app import HastaVakApp


def main():
    """Create the Tkinter root window and launch HastaVak."""
    root = tk.Tk()
    app = HastaVakApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
