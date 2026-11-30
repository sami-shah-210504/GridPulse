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


def _writable_dir(*candidates):
    for path in candidates:
        if os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK):
            return path
    return None  # let gunicorn fall back to its default


# Gunicorn keeps a small heartbeat file per worker. On ECS Fargate the writable /tmp
# volume is owned by root while the container runs as the non-root user "app", so
# creating it there failed with PermissionError and every task exited with code 255
# (found with the AWS assistant, 29 Nov). /dev/shm is a tmpfs every container gets,
# writable by any user and in memory, which is what Gunicorn recommends in containers.
worker_tmp_dir = _writable_dir(os.environ.get("GUNICORN_WORKER_TMP_DIR", "/dev/shm"), "/dev/shm", "/tmp")
