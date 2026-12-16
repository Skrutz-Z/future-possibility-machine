"""Entry point for Streamlit Community Cloud (and `streamlit run streamlit_app.py` locally)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from possibility_machine.ui_app import main  # noqa: E402

if __name__ == "__main__":  # spawned agent processes import this file but must not run the app
    main()
