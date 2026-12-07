FROM python:3.11-slim

# flac is needed by the google_free speech option.
RUN apt-get update \
    && apt-get install -y --no-install-recommends flac \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Packages first, so changing the code doesn't reinstall them.
COPY requirements-core.txt requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

# .dockerignore allows only the files the web app needs.
COPY . .

# Run as a user with no special rights, who can read the code but not change it.
RUN chmod -R a+rX /app && useradd --no-create-home --uid 10001 aura
USER aura

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
