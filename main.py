"""HastaVak application entry point (webview version).

Launches a desktop window using pywebview with an HTML/CSS/JS frontend
and a Python backend handling OpenCV, MediaPipe, and scikit-learn.
"""

import os
import sys
import webview

from api import Api

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

HTML_FILE = os.path.join(ROOT, "web", "index.html")


def main():
    """Create the webview window and start the application."""
    api = Api()

    window = webview.create_window(
        title="HastaVak (हस्तवाक्) - Hand Gesture Recognition",
        url=HTML_FILE,
        js_api=api,
        width=1100,
        height=750,
        min_size=(900, 650),
        text_select=False,
    )

    # Clean up resources when the window closes.
    def on_closed():
        api.close()

    window.events.closed += on_closed

    webview.start(debug=False)


if __name__ == "__main__":
    main()
