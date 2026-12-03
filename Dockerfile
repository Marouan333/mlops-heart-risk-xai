FROM python:3.10-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY data/ data/
COPY src/ src/
COPY monitoring/ monitoring/
# Le modele et l'explainer sont entraines et versionnes (MLflow) au build : image reproductible.
RUN python -m src.train
RUN useradd -m api && chown -R api /app
USER api
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
