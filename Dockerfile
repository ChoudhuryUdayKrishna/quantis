FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/home/quantis
WORKDIR /srv/quantis
COPY pyproject.toml .
COPY src src
RUN pip install --no-cache-dir '.[postgres]' && useradd --create-home quantis && mkdir /archive && chown quantis /archive
COPY app app
COPY .streamlit/config.toml .streamlit/config.toml
COPY data/sample data/sample
ENV DATABASE_URL=sqlite:////archive/quantis.db
USER quantis
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"
CMD ["streamlit","run","app/dashboard.py","--server.address=0.0.0.0"]
