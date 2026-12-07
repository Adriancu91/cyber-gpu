# S141's window positions (Kronos, integrare/kronos/ORACOL_DATE_REALE) for any batch, drawn by PyTorch itself.
# Usage: python3 loturi.py 8 9   -> writes loturi_l8.i64, loturi_l9.i64 (10 rows of int64 LE) and prints their SHA-256.
import hashlib, struct, sys
import torch

TOTAL = 1341190791
for lot in [int(a) for a in sys.argv[1:]] or [2, 6]:
    g = torch.Generator().manual_seed(1134)
    rows = [torch.randint(TOTAL - 512 - 1, (lot,), generator=g).tolist() for _ in range(10)]
    data = b"".join(struct.pack("<q", v) for r in rows for v in r)
    open(f"loturi_l{lot}.i64", "wb").write(data)
    print(lot, rows[0], rows[9], hashlib.sha256(data).hexdigest())
