# Compares chunk sizes on the dev questions (retrieval only, no Gemini calls).
# For each size: re-ingest all PDFs, then run hybrid + re-ranking on the dev split.
# Run with: python -m scripts.chunk_size_sweep
# It takes about 10 minutes per size. The database is left at the default size (1000).
import os
import subprocess
import sys

SIZES = [500, 1500, 1000]  # the default size goes last, so the database ends up as before
OVERLAP_SHARE = 0.15       # overlap is 15% of the chunk size (150 for 1000)

for size in SIZES:
    env = dict(os.environ, CHUNK_SIZE=str(size), CHUNK_OVERLAP=str(round(size * OVERLAP_SHARE)))
    print(f"\n=== chunk size {size}, overlap {env['CHUNK_OVERLAP']} ===", flush=True)
    subprocess.run([sys.executable, "-m", "app.ingest"], check=True, env=env)
    subprocess.run(
        [sys.executable, "-m", "app.evaluate", "--method", "hybrid_rerank",
         "--split", "dev", "--name", f"hybrid_rerank_c{size}"],
        check=True, env=env,
    )

subprocess.run([sys.executable, "-m", "app.compare", "dev"], check=True)
print("\nDone. Pick the size with the best evidence recall@5 and MRR, and check page-bounded "
      "chunks: smaller chunks can split an evidence quote in two, which counts as a miss.")
