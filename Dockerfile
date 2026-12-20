FROM python:3.12-slim

WORKDIR /app

# dependencies first, so this layer is cached when only the code changes.
# The extra index gives the small CPU-only build of PyTorch (the default PyPI wheel pulls in multi-gigabyte CUDA libraries).
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .
ENV PYTHONPATH=/app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
