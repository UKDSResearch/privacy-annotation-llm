#!/usr/bin/env python3
"""
classify_privacy_concept.py

Classify survey-variable text rows against a privacy concept (e.g. General
Health, Religion) with a Gemma model served by Ollama. The concept's system
prompt is always supplied via --prompt-file, so the same script works for any
privacy concept without code changes. Built for large inputs (millions of
rows across several files):

  * Batches many rows per request and runs several requests in parallel.
  * Classifies each distinct text only once (duplicates are common in
    variable metadata), keyed by a hash of the text.
  * Caches every result in SQLite, so an interrupted run resumes where it
    stopped. Just run the same command again.
  * Validates the model's CSV. If rows are missing or malformed, the batch is
    split and retried until single rows; rows that still fail are written as
    decision=error and retried on the next run.
  * Works out 'decision' from 'score' using the prompt's thresholds, so the
    two columns always agree. The model's own decision is kept in the cache
    for auditing.

Input:  a folder of .csv / .tsv / .txt / .parquet files. For CSV/TSV the
        column named 'text' is used (or the only column); .txt is one
        record per line.
Output: <output-dir>/<file>_classified.csv              text,score,decision
        <output-dir>/privacy_concept_candidates.csv     include + review rows from all files
        <output-dir>/cache_<model>_<hash>.sqlite        result cache (resume state)
        <output-dir>/classify.log

Requires only the Python 3.9+ standard library (pyarrow only for .parquet).

Example:
    # trial run on the first 200 rows of each file
    python classify_privacy_concept.py ./data ./out --prompt-file prompts/general_health_prompt.txt --model gemma3:12b --limit 200

    # full run
    OLLAMA_NUM_PARALLEL=4 ollama serve      # in another terminal
    python classify_privacy_concept.py ./data ./out --prompt-file prompts/religion_prompt.txt --model gemma3:12b --workers 4

    # full run with --prefilter: skip the LLM for rows that don't contain both
    # a concept word and a response-scale/category word (scored 0.00/exclude).
    # Patterns are concept-specific, so tailor them to the prompt in use, and
    # check them on a sample (e.g. --limit) before relying on them for a full run.
    python classify_privacy_concept.py ./data ./out --prompt-file prompts/general_health_prompt.txt --model gemma3:12b \\
        --prefilter \\
        --prefilter-pattern-1 'health|hlth|well[\\s_-]?being' \\
        --prefilter-pattern-2 'excellent|good|very\\s+good|\\bfair\\b|\\bpoor\\b|\\bbad\\b'
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------
# The system prompt is always loaded from --prompt-file (e.g. one of the
# concept-specific prompts under prompts/, such as general_health_prompt.txt
# or religion_prompt.txt). There is no built-in prompt, so this script works
# for any privacy concept without code changes.

# Appended to each request. Rows are numbered, and the model returns the row
# number instead of repeating the text. That cuts output tokens a lot and
# avoids broken CSV when a text contains commas or quotes. The script puts
# the original text back in the output file, so the final columns are still
# text,score,decision.
BATCH_INSTRUCTIONS = """Batch format:
Below are {n} rows. Each line is: <row id><TAB><text>
Classify every row independently.

Return CSV only, starting with this header line:
id,score,decision
- Put the row id in place of the text column. Do not repeat the text.
- Exactly one line per input row ({n} lines), in the same order, with the same ids.
- score must be one of 0.00, 0.25, 0.50, 0.75, 1.00.
- No code fences, no notes.

Rows:
"""

# Optional cheap pre-filter (--prefilter): rows that don't match both of
# these word sets get score 0.00 / exclude without an LLM call. A row must
# contain at least one word from --prefilter-pattern-1 AND one from
# --prefilter-pattern-2 (e.g. a concept word and a response-scale word).
# These are concept-specific, so there are no built-in defaults; supply both
# patterns on the command line when using --prefilter. Check it on a sample
# before using it on a full run.

SUPPORTED_EXTS = {".csv", ".tsv", ".txt", ".parquet"}
DECISIONS = {"include", "review", "exclude"}
WS_RE = re.compile(r"\s+")
FENCE_RE = re.compile(r"^\s*```[A-Za-z]*\s*$", re.MULTILINE)

log = logging.getLogger("classify")

# Talk to Ollama directly, ignoring any HTTP(S)_PROXY in the environment.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class FatalError(Exception):
    """Unrecoverable problem (server unreachable, model missing)."""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def decide(score: float) -> str:
    """Decision from score, following the prompt's thresholds."""
    if score >= 0.75:
        return "include"
    if score >= 0.5:
        return "review"
    return "exclude"


def prefilter_matches(prefilter, text: str) -> bool:
    """True if text matches at least one word from every pattern in prefilter."""
    return all(pattern.search(text) for pattern in prefilter)


def hash_text(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, _ = divmod(rem, 60)
    if d:
        return f"{d}d{h:02d}h{m:02d}m"
    return f"{h}h{m:02d}m" if h else f"{m}m"


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

def read_texts(path: Path, text_column: str, has_header: bool, limit: int | None):
    """Yield the text value of every record in a file."""
    ext = path.suffix.lower()

    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise FatalError("Reading .parquet files needs pyarrow (pip install pyarrow).")
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        lowered = [n.lower() for n in names]
        col = names[lowered.index(text_column.lower())] if text_column.lower() in lowered else names[0]
        n = 0
        for batch in pf.iter_batches(columns=[col], batch_size=65536):
            for v in batch.column(0).to_pylist():
                yield "" if v is None else str(v)
                n += 1
                if limit and n >= limit:
                    return
        return

    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        if ext == ".txt":
            for i, line in enumerate(f):
                if limit and i >= limit:
                    return
                yield line.rstrip("\r\n")
            return

        reader = csv.reader(f, delimiter="\t" if ext == ".tsv" else ",")
        idx = 0
        if has_header:
            header = next(reader, None)
            if header is None:
                return
            lowered = [h.strip().lower() for h in header]
            if text_column.lower() in lowered:
                idx = lowered.index(text_column.lower())
            elif len(header) == 1:
                idx = 0
            else:
                raise FatalError(
                    f"{path.name}: no column named '{text_column}' (found {header}). "
                    f"Use --text-column."
                )
        for i, row in enumerate(reader):
            if limit and i >= limit:
                return
            yield row[idx] if idx < len(row) else ""


# --------------------------------------------------------------------------
# Result cache
# --------------------------------------------------------------------------

class Cache:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS results ("
            " hash TEXT PRIMARY KEY,"
            " score REAL NOT NULL,"
            " decision TEXT NOT NULL,"
            " model_decision TEXT)"
        )
        self.conn.commit()

    def lookup(self, hashes) -> dict:
        out = {}
        hs = list(hashes)
        for i in range(0, len(hs), 900):
            chunk = hs[i:i + 900]
            q = "SELECT hash, score, decision FROM results WHERE hash IN ({})".format(",".join("?" * len(chunk)))
            for h, s, d in self.conn.execute(q, chunk):
                out[h] = (s, d)
        return out

    def put_many(self, rows) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO results VALUES (?,?,?,?)", rows)
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()


# --------------------------------------------------------------------------
# Ollama
# --------------------------------------------------------------------------

def check_server(host: str, model: str) -> None:
    try:
        with _OPENER.open(host.rstrip("/") + "/api/tags", timeout=15) as r:
            tags = json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise FatalError(f"Cannot reach Ollama at {host}: {e}")
    names = set()
    for m in tags.get("models", []):
        names.add(m.get("name", ""))
        names.add(m.get("model", ""))
    if model not in names and f"{model}:latest" not in names:
        avail = ", ".join(sorted(n for n in names if n)) or "none"
        raise FatalError(f"Model '{model}' is not pulled in Ollama. Run: ollama pull {model}\nAvailable: {avail}")


def build_user_message(texts, max_chars: int) -> str:
    lines = []
    for i, t in enumerate(texts, 1):
        clean = WS_RE.sub(" ", t).strip()
        if len(clean) > max_chars:
            clean = clean[:max_chars] + " ..."
        lines.append(f"{i}\t{clean}")
    return BATCH_INSTRUCTIONS.format(n=len(texts)) + "\n".join(lines)


def parse_reply(content: str, n: int) -> dict:
    """Parse the model's CSV into {row_id: (score, model_decision)}.

    Reads score and decision from the last two columns, so a model that
    repeats the text (unquoted commas included) still parses. Falls back to
    row order if the model left out the ids but returned exactly n rows.
    """
    content = FENCE_RE.sub("", content or "")
    keyed, ordered = {}, []
    for row in csv.reader(io.StringIO(content)):
        row = [c.strip() for c in row]
        if len(row) < 3:
            continue
        try:
            score = float(row[-2])
        except ValueError:
            continue  # header or junk line
        if score != score:  # NaN  # noqa: PLR0124
            continue
        score = round(min(1.0, max(0.0, score)), 2)
        md = row[-1].strip().strip('"').lower()
        md = md if md in DECISIONS else ""
        ordered.append((score, md))
        key = row[0].strip('"')
        if key.isdigit() and 1 <= int(key) <= n and int(key) not in keyed:
            keyed[int(key)] = (score, md)
    if not keyed and len(ordered) == n:
        return {i: v for i, v in enumerate(ordered, 1)}
    return keyed


class Classifier:
    def __init__(self, args, system_prompt: str):
        self.host = args.host.rstrip("/")
        self.url = self.host + "/api/chat"
        self.model = args.model
        self.system_prompt = system_prompt
        self.timeout = args.timeout
        self.retries = args.retries
        self.max_chars = args.max_chars
        self.keep_alive = args.keep_alive
        self.options = {
            "temperature": args.temperature,
            "seed": 42,
            "num_ctx": args.num_ctx,
        }
        self.think = args.think

    def _post(self, user_msg: str, n_rows: int) -> str | None:
        payload = {
            "model": self.model,
            "stream": False,
            "keep_alive": self.keep_alive,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_msg},
            ],
            "options": dict(self.options, num_predict=24 * n_rows + 64),
        }
        if self.think != "auto":
            payload["think"] = self.think == "on"
        data = json.dumps(payload).encode("utf-8")

        last_err = None
        for attempt in range(1, self.retries + 1):
            try:
                req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
                with _OPENER.open(req, timeout=self.timeout) as r:
                    body = json.loads(r.read().decode("utf-8"))
                return body.get("message", {}).get("content", "")
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:300]
                if e.code == 404:
                    raise FatalError(f"Ollama 404 for model '{self.model}': {detail}")
                last_err = f"HTTP {e.code}: {detail}"
            except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
                last_err = repr(e)
            log.warning("request failed (attempt %d/%d, %d rows): %s", attempt, self.retries, n_rows, last_err)
            time.sleep(min(60, 2 ** attempt))

        # Still failing. If the server is down, stop the run (progress is
        # cached). If it is up, the batch is the problem: return None so
        # the caller splits it.
        try:
            with _OPENER.open(self.host + "/api/tags", timeout=15):
                pass
        except Exception as e:  # noqa: BLE001
            raise FatalError(f"Ollama at {self.host} is unreachable: {e}")
        return None

    def classify(self, items):
        """items: list of (hash, text).
        Returns (results {hash: (score, decision, model_decision)}, failed [(hash, text)], n_requests)."""
        results, failed = {}, []
        stack, n_requests = [items], 0
        while stack:
            batch = stack.pop()
            n_requests += 1
            content = self._post(build_user_message([t for _, t in batch], self.max_chars), len(batch))
            parsed = parse_reply(content, len(batch)) if content is not None else {}

            missing = []
            for i, (h, t) in enumerate(batch, 1):
                if i in parsed:
                    score, md = parsed[i]
                    results[h] = (score, decide(score), md)
                else:
                    missing.append((h, t))
            if not missing:
                continue
            if len(batch) == 1:
                log.warning("row failed after retries: %r | reply: %r", batch[0][1][:200], (content or "")[:300])
                failed.append(batch[0])
            elif len(missing) < len(batch):
                stack.append(missing)            # retry only the rows that were missing
            else:
                mid = len(batch) // 2            # nothing usable: split in half
                stack.append(batch[mid:])
                stack.append(batch[:mid])
        return results, failed, n_requests


# --------------------------------------------------------------------------
# Progress
# --------------------------------------------------------------------------

class Progress:
    def __init__(self, label: str, total: int, every: float = 10.0):
        self.label, self.total, self.every = label, total, every
        self.done = 0
        self.start = self.last = time.time()

    def update(self, n: int, force: bool = False) -> None:
        self.done += n
        now = time.time()
        if not force and now - self.last < self.every:
            return
        self.last = now
        rate = self.done / max(1e-9, now - self.start)
        eta = (self.total - self.done) / rate if rate > 0 else 0
        pct = 100.0 * self.done / self.total if self.total else 100.0
        print(f"  {self.label}: {self.done:,}/{self.total:,} ({pct:.1f}%)  "
              f"{rate:.1f} rows/s  ETA {fmt_duration(eta)}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def process_file(path: Path, args, cache: Cache, clf: Classifier, prefilter, cand_writer, totals: Counter) -> None:
    t0 = time.time()
    texts = list(read_texts(path, args.text_column, not args.no_header, args.limit))
    hashes = [hash_text(t) for t in texts]

    unique = {}
    for h, t in zip(hashes, texts):
        unique.setdefault(h, t)

    lookup = cache.lookup(unique.keys())   # {hash: (score, decision)}
    n_cached = len(lookup)
    todo, n_pre = [], 0
    for h, t in unique.items():
        if h in lookup:
            continue
        if not t.strip() or (prefilter is not None and not prefilter_matches(prefilter, t)):
            lookup[h] = (0.0, "exclude")   # not cached, so changing the pre-filter takes effect
            n_pre += 1
            continue
        todo.append((h, t))

    msg = (f"{path.name}: {len(texts):,} rows, {len(unique):,} unique, {n_cached:,} cached, "
           f"{n_pre:,} pre-filtered/empty, {len(todo):,} to classify")
    print(msg, file=sys.stderr, flush=True)
    log.info(msg)

    failed = set()
    if todo:
        batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
        progress = Progress(path.name, len(todo))
        ex = ThreadPoolExecutor(max_workers=args.workers)
        batch_iter = iter(batches)
        inflight = set()

        def refill():
            while len(inflight) < args.workers * 2:
                b = next(batch_iter, None)
                if b is None:
                    return
                inflight.add(ex.submit(clf.classify, b))

        try:
            refill()
            while inflight:
                done, inflight = wait(inflight, timeout=1.0, return_when=FIRST_COMPLETED)
                for fut in done:
                    res, fl, n_req = fut.result()      # FatalError propagates
                    cache.put_many([(h, s, d, md) for h, (s, d, md) in res.items()])
                    for h, (s, d, _) in res.items():
                        lookup[h] = (s, d)
                    failed.update(h for h, _ in fl)
                    totals["requests"] += n_req
                    totals["model_disagreed"] += sum(1 for s, d, md in res.values() if md and md != d)
                    progress.update(len(res) + len(fl))
                refill()
            progress.update(0, force=True)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    # Write the output file (temp file first, then rename).
    out_path = Path(args.output_dir) / f"{path.stem}_classified.csv"
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    counts = Counter()
    with open(tmp_path, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["text", "score", "decision"])
        for h, t in zip(hashes, texts):
            if h in lookup:
                s, d = lookup[h]
                w.writerow([t, f"{s:.2f}", d])
            else:
                d = "error"
                w.writerow([t, "", d])
            counts[d] += 1
            if d in ("include", "review"):
                cand_writer.writerow([path.name, t, f"{s:.2f}", d])
    os.replace(tmp_path, out_path)

    totals.update(counts)
    summary = ", ".join(f"{k}={counts[k]:,}" for k in ("include", "review", "exclude", "error"))
    msg = f"  -> {out_path.name}: {summary}  ({fmt_duration(time.time() - t0)})"
    print(msg, file=sys.stderr, flush=True)
    log.info(msg)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Classify survey variables against a privacy concept using a Gemma model on Ollama.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input_dir", help="Folder containing the data files")
    p.add_argument("output_dir", help="Folder for results, cache and log")
    p.add_argument("--model", default="gemma3:12b", help="Ollama model tag")
    p.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                   help="Ollama base URL")
    p.add_argument("--batch-size", type=int, default=20, help="Rows per request")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel requests (match OLLAMA_NUM_PARALLEL on the server)")
    p.add_argument("--num-ctx", type=int, default=8192, help="Context window per request")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=int, default=300, help="Seconds per request")
    p.add_argument("--retries", type=int, default=3, help="Attempts per request on HTTP/network errors")
    p.add_argument("--max-chars", type=int, default=1500, help="Truncate each text to this many chars in the prompt")
    p.add_argument("--keep-alive", default="30m", help="How long Ollama keeps the model loaded")
    p.add_argument("--think", choices=["auto", "on", "off"], default="auto",
                   help="Send Ollama's 'think' flag (only for models that support thinking)")
    p.add_argument("--text-column", default="text", help="Column holding the text (CSV/TSV/Parquet)")
    p.add_argument("--no-header", action="store_true", help="CSV/TSV files have no header row")
    p.add_argument("--limit", type=int, default=None, help="Only process the first N rows of each file (for trials)")
    p.add_argument("--files", nargs="*", default=None, help="Only process these file names within input_dir")
    p.add_argument("--prompt-file", required=True,
                   help="Path to the file holding the system prompt for the privacy concept to classify (required)")
    p.add_argument("--prefilter", action="store_true",
                   help="Skip the LLM for rows missing a concept word or a response-scale word "
                        "(scored 0.00/exclude); requires --prefilter-pattern-1 and --prefilter-pattern-2")
    p.add_argument("--prefilter-pattern-1", default=None,
                   help="Regex for the concept-word set used by --prefilter (case-insensitive)")
    p.add_argument("--prefilter-pattern-2", default=None,
                   help="Regex for the response-scale/category word set used by --prefilter (case-insensitive)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    raise_csv_field_limit()

    in_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    if not in_dir.is_dir():
        print(f"Input folder not found: {in_dir}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(out_dir / "classify.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    if args.files:
        wanted = set(args.files)
        files = [p for p in files if p.name in wanted]
    if not files:
        print(f"No {'/'.join(sorted(SUPPORTED_EXTS))} files found in {in_dir}", file=sys.stderr)
        return 2

    if args.prefilter and not (args.prefilter_pattern_1 and args.prefilter_pattern_2):
        print("ERROR: --prefilter requires both --prefilter-pattern-1 and --prefilter-pattern-2",
              file=sys.stderr)
        return 2

    system_prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    # The cache is tied to model + prompt, so changing either starts a new cache.
    tag = hashlib.sha1(f"{args.model}\n{system_prompt}\n{BATCH_INSTRUCTIONS}\n{args.max_chars}".encode()).hexdigest()[:10]
    cache_path = out_dir / f"cache_{re.sub(r'[^A-Za-z0-9._-]', '_', args.model)}_{tag}.sqlite"
    prefilter = (
        (re.compile(args.prefilter_pattern_1, re.IGNORECASE),
         re.compile(args.prefilter_pattern_2, re.IGNORECASE))
        if args.prefilter else None
    )

    try:
        check_server(args.host, args.model)
    except FatalError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"Model {args.model} @ {args.host} | {len(files)} file(s) | batch {args.batch_size} x "
          f"{args.workers} workers | cache {cache_path.name}", file=sys.stderr, flush=True)
    log.info("start: model=%s files=%s args=%s", args.model, [f.name for f in files], vars(args))

    cache = Cache(cache_path)
    clf = Classifier(args, system_prompt)
    totals = Counter()
    t0 = time.time()
    cand_path = out_dir / "privacy_concept_candidates.csv"
    cand_tmp = cand_path.with_name(cand_path.name + ".tmp")

    try:
        with open(cand_tmp, "w", encoding="utf-8", newline="") as cf:
            cand_writer = csv.writer(cf)
            cand_writer.writerow(["source_file", "text", "score", "decision"])
            for path in files:
                process_file(path, args, cache, clf, prefilter, cand_writer, totals)
        os.replace(cand_tmp, cand_path)
    except KeyboardInterrupt:
        cache.close()
        print("\nInterrupted. Finished results are cached; run the same command again to resume.",
              file=sys.stderr, flush=True)
        os._exit(130)
    except FatalError as e:
        cache.close()
        print(f"\nERROR: {e}\nFinished results are cached; fix the problem and run the same command again.",
              file=sys.stderr, flush=True)
        os._exit(1)

    cache.close()
    print(
        f"\nDone in {fmt_duration(time.time() - t0)}. "
        f"include={totals['include']:,} review={totals['review']:,} exclude={totals['exclude']:,} "
        f"error={totals['error']:,} | requests={totals['requests']:,} | "
        f"model decision differed from score rule: {totals['model_disagreed']:,}\n"
        f"Candidates: {cand_path}",
        file=sys.stderr,
    )
    if totals["error"]:
        print("Rows marked 'error' were not cached. Run again to retry them.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
