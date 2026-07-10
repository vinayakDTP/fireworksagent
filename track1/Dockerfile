FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY agent.py /app/agent.py

ENTRYPOINT ["python", "/app/agent.py"]
