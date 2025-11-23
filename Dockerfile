# Use official Python runtime as a parent image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files
COPY . /app

# Expose port
EXPOSE 5000

# Run the Flask app (for production consider using gunicorn)
CMD ["python", "app.py"]
