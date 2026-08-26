FROM python:3.12-slim

# lxml and reportlab ship wheels, so no build toolchain is needed at runtime.
WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

ENV TA_INBOX_DIR=/data/inbox \
    TA_OUTPUT_DIR=/data/output \
    PYTHONUNBUFFERED=1

VOLUME ["/data"]
EXPOSE 8777

# Watch by default; override the command to run a one-off `ta study ...`.
ENTRYPOINT ["ta"]
CMD ["watch", "--interval", "20"]
