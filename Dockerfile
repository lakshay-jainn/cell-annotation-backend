FROM python:3.10-slim

WORKDIR /app

# constraints.txt holds the exact versions, so a rebuild cannot change how cells are detected
COPY requirements.txt constraints.txt .
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY . .

#this will be replaced by docker compose
CMD ["python", "server.py"]
