# Third-Party Open-Source Libraries

All application source code under `src/drone_analyst/` is independently implemented for this project.
The project uses the following third-party open-source packages (installed via PyPI, not copied into application source):

- **FastAPI** & **Starlette** (MIT)
- **Uvicorn** (BSD-3-Clause)
- **Pydantic** & **PyYAML** (MIT)
- **NumPy** (BSD-3-Clause)
- **OpenCV (`opencv-python-headless`)** (Apache-2.0)
- **Pillow** (HPND)
- **Pandas** (BSD-3-Clause)
- **Streamlit** (Apache-2.0)
- **LangChain / `langchain-core` / `langchain-openai` / `langchain-google-genai`** (MIT)
- **Google GenAI SDK (`google-genai`)** & **OpenAI SDK (`openai`)** (Apache-2.0)
- **pytest** & **ruff** (MIT, dev dependencies)

Optional computer-vision dependency (not installed or required by default):
- **Ultralytics** (`AGPL-3.0`) — only imported lazily if `detector_backend="ultralytics"` is explicitly selected.
