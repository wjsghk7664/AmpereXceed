#!/usr/bin/env python3
"""Losslessly strip role=="vision" tensors from a FITQ 1.0 container (.fitq).

Saves ~1.56 GiB on NemoChonk-Nano-95B (and ~1.6 GiB on NemoChonk-Flash-422B) for
text-only deployments without re-quantizing or modifying any LLM weight byte.

Preserves strict FITQ 1.0 container invariants (FORMAT.md §3.1-§3.3, §4.2.1):
  - Sorted (tensor_name, part_name) payload order
  - 64-byte alignment between parts (zero-filled gaps), zero trailing bytes
  - Exact recomputation of meta.tensor_sha256, meta.weights_sha256, and meta.signature
  - Built-in self-verification of container integrity after writing

Usage:
  python scripts/fitq_strip_vision.py INPUT_MODEL.fitq OUTPUT_MODEL.fitq
  python scripts/fitq_strip_vision.py INPUT_DIR OUTPUT_DIR --copy-companions
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

ALIGN = 64
COPY_CHUNK = 16 * 1024 * 1024  # 16 MiB streaming copy


def align64(n: int) -> int:
    return (n + (ALIGN - 1)) & ~(ALIGN - 1)


def read_fitq_header(path: Path) -> tuple[dict, int, int]:
    file_size = path.stat().st_size
    if file_size < 16:
        raise ValueError(f"{path}: file shorter than 16 bytes")
    with path.open("rb") as f:
        prefix = f.read(16)
        if prefix[:4] != b"FITQ":
            raise ValueError(f"{path}: not a FITQ container (magic={prefix[:4]!r})")
        cver = struct.unpack_from("<I", prefix, 4)[0]
        if cver != 1:
            raise ValueError(f"{path}: unsupported container version {cver} != 1")
        hdr_len = struct.unpack_from("<Q", prefix, 8)[0]
        if hdr_len > file_size - 16 or ((16 + hdr_len) % ALIGN) != 0:
            raise ValueError(f"{path}: invalid header length {hdr_len}")
        hdr_raw = f.read(hdr_len)
    hdr_text = hdr_raw.rstrip(b" ").decode("utf-8")
    hdr = json.loads(hdr_text)
    return hdr, 16 + hdr_len, file_size


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(COPY_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_fitq_container(path: Path, *, verify_payload: bool = True) -> tuple[int, int]:
    """Verify FITQ 1.0 prefix, signature, weights_sha256, strict §3.3 part layout, and per-tensor payload SHA-256."""
    hdr, payload_off, file_size = read_fitq_header(path)
    with path.open("rb") as f:
        f.seek(16)
        hdr_bytes = f.read(payload_off - 16).rstrip(b" ")
    hdr_str = hdr_bytes.decode("utf-8")

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    tsha = meta["tensor_sha256"]
    if set(tsha.keys()) != set(tensors.keys()):
        raise ValueError("meta.tensor_sha256 keys do not match tensors keys")

    # Verify weights_sha256 over canonical serialized JSON strings
    tsha_json = json.dumps(tsha, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    tensors_json = json.dumps(tensors, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    want_w = hashlib.sha256(
        ('{"tensor_sha256":' + tsha_json + ',"tensors":' + tensors_json + "}").encode("utf-8")
    ).hexdigest()
    if meta["weights_sha256"] != want_w:
        raise ValueError(f"weights_sha256 mismatch: header={meta['weights_sha256']} computed={want_w}")

    # Verify signature over header text with meta.signature replaced by 64 zeros
    sig = meta["signature"]
    sig_needle = f'"signature":"{sig}"'
    if hdr_str.count(sig_needle) != 1:
        raise ValueError("meta.signature span lookup failed")
    zeroed = hdr_str.replace(sig_needle, '"signature":"' + ("0" * 64) + '"', 1)
    want_sig = hashlib.sha256(zeroed.encode("utf-8")).hexdigest()
    if sig != want_sig:
        raise ValueError(f"signature mismatch: header={sig} computed={want_sig}")

    # Verify strict §3.3 sorted part layout, zero-filled alignment gaps, zero trailing bytes, and actual tensor SHA-256.
    plen = file_size - payload_off
    end = 0
    first = True
    n_parts = 0
    with path.open("rb") as f:
        for tname in sorted(tensors.keys()):
            parts = tensors[tname]["parts"]
            th = hashlib.sha256() if verify_payload else None
            for pname in sorted(parts.keys()):
                off, nb = int(parts[pname][0]), int(parts[pname][1])
                want_off = 0 if first else align64(end)
                first = False
                if off != want_off:
                    raise ValueError(f"tensors[{tname!r}].parts[{pname!r}]: offset {off} != expected {want_off}")
                if verify_payload:
                    if off > end:
                        f.seek(payload_off + end)
                        gap = f.read(off - end)
                        if any(gap):
                            raise ValueError(f"non-zero alignment gap before tensors[{tname!r}].parts[{pname!r}]")
                    f.seek(payload_off + off)
                    rem = nb
                    while rem > 0:
                        chunk = f.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise ValueError(f"unexpected EOF verifying tensors[{tname!r}].parts[{pname!r}]")
                        th.update(chunk)
                        rem -= len(chunk)
                end = off + nb
                n_parts += 1
            if verify_payload:
                got_tsha = th.hexdigest()
                if got_tsha != tsha[tname]:
                    raise ValueError(
                        f"tensor_sha256 mismatch for {tname!r}: header={tsha[tname]} actual={got_tsha}"
                    )
    if end != plen:
        raise ValueError(f"payload size {plen} != final part end {end}")
    return len(tensors), n_parts


def strip_fitq_vision(src_path: Path, dst_path: Path, verify: bool = True) -> dict:
    verify_fitq_container(src_path, verify_payload=False)
    hdr, src_payload_off, src_size = read_fitq_header(src_path)
    src_tensors: dict = hdr["tensors"]
    src_meta: dict = hdr["meta"]
    src_tsha: dict = src_meta["tensor_sha256"]

    # Identify kept vs removed tensors (also drop any signs record referenced ONLY by removed vision tensors).
    vision_names = {k for k, rec in src_tensors.items() if rec.get("role") == "vision"}
    if not vision_names:
        raise ValueError(f"{src_path}: no role=='vision' tensors found (already text-only)")

    kept_non_signs = {
        k for k, rec in src_tensors.items()
        if k not in vision_names and rec.get("kind") != "signs"
    }
    referenced_signs = set()
    for k in kept_non_signs:
        for sk in ("sign_in", "sign_out"):
            sv = src_tensors[k].get(sk)
            if isinstance(sv, str):
                referenced_signs.add(sv)
    vision_only_signs = {
        k for k, rec in src_tensors.items()
        if rec.get("kind") == "signs"
        and k not in referenced_signs
        and any(src_tensors[v].get(sk) == k for v in vision_names for sk in ("sign_in", "sign_out"))
    }
    drop_names = vision_names | vision_only_signs
    kept_names = sorted(k for k in src_tensors.keys() if k not in drop_names)

    # Plan new 64-byte aligned offsets in strict sorted (tensor_name, part_name) order (§3.3).
    new_tensors: dict = {}
    new_tsha: dict = {}
    copy_plan: list[tuple[str, list[tuple[int, int, int]]]] = []  # (tname, [(src_abs_off, dst_rel_off, nbytes)])
    cur_end = 0
    first = True
    dropped_bytes = 0
    for k in drop_names:
        for _, nb in src_tensors[k]["parts"].values():
            dropped_bytes += int(nb)

    for tname in kept_names:
        rec = dict(src_tensors[tname])
        old_parts = rec["parts"]
        new_parts = {}
        t_spans: list[tuple[int, int, int]] = []
        for pname in sorted(old_parts.keys()):
            old_off, nb = int(old_parts[pname][0]), int(old_parts[pname][1])
            new_off = 0 if first else align64(cur_end)
            first = False
            new_parts[pname] = [new_off, nb]
            t_spans.append((src_payload_off + old_off, new_off, nb))
            cur_end = new_off + nb
        copy_plan.append((tname, t_spans))
        rec["parts"] = new_parts
        new_tensors[tname] = rec
        new_tsha[tname] = src_tsha[tname]

    # Build updated header with exact §4.2.1 integrity hashes.
    new_meta = dict(src_meta)
    new_meta["tensor_sha256"] = new_tsha
    tsha_json = json.dumps(new_tsha, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    tensors_json = json.dumps(new_tensors, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    new_meta["weights_sha256"] = hashlib.sha256(
        ('{"tensor_sha256":' + tsha_json + ',"tensors":' + tensors_json + "}").encode("utf-8")
    ).hexdigest()
    new_meta["signature"] = "0" * 64

    new_hdr = {
        "format": "FITQ",
        "version": 1,
        "meta": new_meta,
        "tensors": new_tensors,
    }
    hdr_zero_bytes = json.dumps(new_hdr, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode("utf-8")
    sig = hashlib.sha256(hdr_zero_bytes).hexdigest()
    new_meta["signature"] = sig
    hdr_final_bytes = json.dumps(new_hdr, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(hdr_final_bytes) != len(hdr_zero_bytes):
        raise RuntimeError("internal error: signature serialization changed header byte length")

    padded_hdr_len = align64(16 + len(hdr_final_bytes)) - 16
    hdr_pad = b" " * (padded_hdr_len - len(hdr_final_bytes))

    # Stream-write into temporary file, verify every kept tensor's actual SHA-256 on the fly AND re-verify
    # the written temporary container BEFORE atomically replacing dst_path!
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    try:
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            fout.write(b"FITQ")
            fout.write(struct.pack("<IQ", 1, padded_hdr_len))
            fout.write(hdr_final_bytes)
            fout.write(hdr_pad)
            written_rel = 0
            for tname, t_spans in copy_plan:
                th = hashlib.sha256()
                for src_abs_off, dst_rel_off, nb in t_spans:
                    if dst_rel_off > written_rel:
                        fout.write(b"\x00" * (dst_rel_off - written_rel))
                        written_rel = dst_rel_off
                    fin.seek(src_abs_off)
                    rem = nb
                    while rem > 0:
                        chunk = fin.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise IOError(f"unexpected EOF reading {src_path} at offset {src_abs_off}")
                        th.update(chunk)
                        fout.write(chunk)
                        rem -= len(chunk)
                    written_rel += nb
                got_tsha = th.hexdigest()
                if got_tsha != src_tsha[tname]:
                    raise ValueError(
                        f"source payload corrupted for {tname!r}: expected tensor_sha256={src_tsha[tname]}, got={got_tsha}"
                    )
        if verify:
            verify_fitq_container(tmp_path, verify_payload=True)
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    dst_size = dst_path.stat().st_size

    return {
        "src_bytes": src_size,
        "dst_bytes": dst_size,
        "saved_bytes": src_size - dst_size,
        "dropped_tensors": len(drop_names),
        "dropped_payload_bytes": dropped_bytes,
        "kept_tensors": len(kept_names),
        "weights_sha256": new_meta["weights_sha256"],
        "signature": sig,
        "source_files": src_meta.get("source_files") or {},
    }


def _validate_source_files_in_dir(root_dir: Path, source_files: dict, label: str) -> None:
    if not isinstance(source_files, dict):
        return
    for rel_name, meta_ent in source_files.items():
        if not isinstance(meta_ent, dict):
            continue
        ent_path = root_dir / rel_name
        if not ent_path.is_file():
            raise ValueError(f"{label} companion missing for meta.source_files[{rel_name!r}]: {ent_path}")
        want_bytes = meta_ent.get("bytes")
        if want_bytes is not None and ent_path.stat().st_size != int(want_bytes):
            raise ValueError(
                f"{label} companion {ent_path} size mismatch vs meta.source_files "
                f"(expected={want_bytes}, got={ent_path.stat().st_size})"
            )
        want_sha = meta_ent.get("sha256")
        if want_sha:
            got_sha = sha256_file(ent_path)
            if got_sha != want_sha:
                raise ValueError(
                    f"{label} companion {ent_path} sha256 mismatch vs meta.source_files "
                    f"(expected={want_sha}, got={got_sha})"
                )


def sync_companions(src_dir: Path, src_fitq_name: str, dst_dir: Path, source_files: dict) -> None:
    """Copy or atomically refresh companion files so dst_dir never mixes stale configs with the new .fitq."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    # 1. Verify source directory companions against meta.source_files before touching dst_dir.
    _validate_source_files_in_dir(src_dir, source_files, "source")

    # 2. Collect top-level companions plus any nested relative paths listed in meta.source_files.
    rel_paths: set[Path] = set()
    for ent in sorted(src_dir.iterdir()):
        if ent.name != src_fitq_name and ent.is_file():
            rel_paths.add(Path(ent.name))
    if isinstance(source_files, dict):
        for rel_name in source_files.keys():
            rp = Path(rel_name)
            if (src_dir / rp).is_file():
                rel_paths.add(rp)

    # 3. Copy/refresh every companion file atomically (skip only when existing target has identical SHA-256).
    for rp in sorted(rel_paths):
        src_ent = src_dir / rp
        target = dst_dir / rp
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and sha256_file(target) == sha256_file(src_ent):
            continue
        tmp_c = target.with_name(target.name + ".tmp")
        try:
            shutil.copy2(src_ent, tmp_c)
            os.replace(tmp_c, target)
        except Exception:
            if tmp_c.exists():
                tmp_c.unlink(missing_ok=True)
            raise

    # 4. Post-check destination companions against meta.source_files.
    _validate_source_files_in_dir(dst_dir, source_files, "output")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Losslessly strip vision encoder tensors (role=='vision') from a FITQ 1.0 .fitq file."
    )
    ap.add_argument("input", type=Path, help="Input .fitq file or FITQ model directory")
    ap.add_argument("output", type=Path, help="Output .fitq file or output FITQ directory")
    ap.add_argument(
        "--copy-companions",
        action="store_true",
        help="When input/output are directories, copy companion config/tokenizer/MTP files to output directory",
    )
    ap.add_argument("--no-verify", action="store_true", help="Skip post-write FITQ 1.0 integrity self-verification")
    args = ap.parse_args()

    src = args.input
    dst = args.output
    if src.is_dir():
        fitqs = sorted(src.glob("*.fitq"))
        if len(fitqs) != 1:
            print(f"error: expected exactly 1 .fitq file in {src}, found {len(fitqs)}", file=sys.stderr)
            return 2
        src_fitq = fitqs[0]
        dst_dir = dst
        dst_fitq = dst_dir / src_fitq.name
    else:
        src_fitq = src
        dst_dir = dst.parent if dst.suffix == ".fitq" else dst
        dst_fitq = dst if dst.suffix == ".fitq" else (dst / src_fitq.name)

    if src_fitq.resolve() == dst_fitq.resolve():
        print("error: input and output paths must differ (refusing unsafe in-place overwrite)", file=sys.stderr)
        return 2

    # Pre-validate source companions BEFORE replacing output FITQ when --copy-companions is requested.
    if args.copy_companions and src.is_dir():
        hdr_in, _, _ = read_fitq_header(src_fitq)
        _validate_source_files_in_dir(src, hdr_in.get("meta", {}).get("source_files") or {}, "source")

    res = strip_fitq_vision(src_fitq, dst_fitq, verify=not args.no_verify)

    if args.copy_companions and src.is_dir():
        sync_companions(src, src_fitq.name, dst_dir, res.get("source_files") or {})

    print(
        f"OK: {src_fitq.name} -> {dst_fitq} | "
        f"dropped {res['dropped_tensors']} vision tensors "
        f"({res['saved_bytes'] / (1024**3):.3f} GiB saved: "
        f"{res['src_bytes'] / (1024**3):.3f} -> {res['dst_bytes'] / (1024**3):.3f} GiB) | "
        f"kept {res['kept_tensors']} tensors | sig={res['signature'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
