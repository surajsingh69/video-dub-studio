FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .
RUN mkdir -p uploads outputs cache temp && chown -R user:user /app

USER user

ENV PORT=10000
ENV HOST=0.0.0.0
EXPOSE 10000

CMD ["python", "app.py"]
