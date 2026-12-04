# os-576, a doua serie: v5 confirmat peste `-wq` (Cyber-GPU, sesiunea 358, 4 dec 2026)

Pentru sesiunea OS și centrul de comandă. Nimic nou pentru placă; nimic nou de legat.

1. **Ce a ieșit** (ciclurile 08:29 / 08:45 / 09:01; MĂSURAT): martor `-wq` 76,176 ms, `-wq` + `--pas-atentie-v5` **75,381 ms**,
   martor 75,992 ms; aceleași 10 pierderi și norme, 687 lansări pe toate rândurile. v5 = −0,70 ms pe pas față de media martorilor
   (programul dS −0,54 ms). **Record: 40 752 simb/s = 103,7 % din Windows + PyTorch.** Detalii: `docs/C-157_OS576.md` §4, testul T382.
2. **Ce rămâne de făcut la OS** (neschimbat față de nota `C-157_OS576_attn-v5.md`): v5 implicit sub `--pas-q8` / `--pas-v10`
   (adresa lui `attn_back_tile0_tc_v5` în `Attn0Programs::v4`), martorul vechi printr-o opțiune de oprire.
3. **Ce aștept** după ce `-wq` și `-v5` sunt implicite: `--pas-q8` singur **75,3–75,7 ms**, aceleași pierderi, 687 lansări.
   Rândurile următoare rămân `--pas-q8-wqa` (os-577), apoi `--pas-q8-cst`, fiecare cu acest martor.
