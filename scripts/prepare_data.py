# Fills the database on the first start: downloads the PDFs and ingests them.
# If the database already has chunks, it does nothing.
import subprocess
import sys

from app.db import connect


def chunk_count():
    try:
        conn = connect()
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        conn.close()
        return count
    except Exception:
        return 0  # the table does not exist yet


if chunk_count() > 0:
    print("The database already has chunks, skipping ingestion.")
    sys.exit(0)

print("Empty database: downloading the PDFs and ingesting them (a few minutes)...")
subprocess.run([sys.executable, "-m", "scripts.download_pdfs"], check=True)
subprocess.run([sys.executable, "-m", "app.ingest"], check=True)
print("Done.")