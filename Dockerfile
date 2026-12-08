# SoundScape AI: the Streamlit app and the analysis engine in one image.
#
#   docker build -t soundscape-ai .
#   docker run --rm -p 8501:8501 soundscape-ai        # app on http://localhost:8501
#   docker run --rm soundscape-ai pytest              # test suite inside the image
#
# See "Docker" in README.md for the command-line engine and mounting a model.

FROM python:3.12-slim

# PYTHONPATH: the code runs from /app/src instead of being pip-installed,
#   because config.py finds models/ relative to its own location.
# NUMBA_CACHE_DIR, MPLCONFIGDIR, PYTEST_ADDOPTS: the app user cannot write
#   to site-packages or /app, so caches go to /tmp or are turned off.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTEST_ADDOPTS="-p no:cacheprovider" \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Dependencies first: a code change then reuses this layer.
# The pip wheels bring their own native libraries (libsndfile with MP3, FLAC
# and Ogg support), so no system packages are needed.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY src/ src/
COPY app/ app/
COPY tests/ tests/
# models/ holds best_model.joblib once Person 2 has trained it; without it
# the app runs in demo mode. It can also be mounted at run time.
COPY models/ models/

# Run as an unprivileged user; the code stays read-only to it.
RUN useradd --create-home --uid 1000 soundscape
USER soundscape

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"]

CMD ["streamlit", "run", "app/streamlit_app.py"]
