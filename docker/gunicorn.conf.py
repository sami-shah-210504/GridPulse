"""Gunicorn settings for the API container. Override with environment variables."""
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = int(os.environ.get("GUNICORN_WORKERS", "2"))
threads = int(os.environ.get("GUNICORN_THREADS", "2"))
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "30"))
graceful_timeout = 20
# Each worker loads its own copy of the model (0.7 MB). Loading in the master and
# forking (preload_app) is avoided: OpenMP runtimes used by xgboost and lightgbm
# can hang in forked children.
preload_app = False
# The app logs one line per request itself (without request bodies), so the
# gunicorn access log would only duplicate it.
accesslog = None
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info")
# /tmp is a tmpfs when the container runs read-only.
worker_tmp_dir = "/tmp"
