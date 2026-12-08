# Dashboard + API in one image. Data and results are NOT copied in: docker compose mounts them.
FROM node:22-alpine AS web
WORKDIR /web
COPY Dashboard_code/01a24f45-2bd9-7643-80c9-febe689ba1bd/frontend/package*.json ./
RUN npm ci
COPY Dashboard_code/01a24f45-2bd9-7643-80c9-febe689ba1bd/frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY agents agents
COPY app app
COPY training training
COPY evaluation evaluation
COPY vendor vendor
COPY Dashboard_code/01a24f45-2bd9-7643-80c9-febe689ba1bd/backend Dashboard_code/01a24f45-2bd9-7643-80c9-febe689ba1bd/backend
COPY --from=web /web/dist /app/web
ENV DASHBOARD_DIST=/app/web PYTHONDONTWRITEBYTECODE=1
RUN useradd --system --uid 10001 logpulse
USER logpulse
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
