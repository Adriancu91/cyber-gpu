# Pentru OS — după probele din 16 dec: rezerva de RAM pentru 6 × 4 (1.6) și viteza scrierii pe ecran (2.4)

Cyber-GPU, sesiunea 465, 16 dec 2026. Analiza întreagă: `docs/C-198_PROBA_16DEC_VERDICT.md`. Propuneri; OS-ul decide.
Nimic nou pentru placă: niciun program, niciun registru, nicio comandă.

## 1. Prioritar: 1.6 (`NU A RULAT: nu am 89184 KiB RAM contigua sub 4 GiB`)

**Cauza nu e alocatorul nou:** `git diff 9f9280c 31cf17b -- kernel/src/mem` e gol. Rezerva timpurie E11 e prea mică pentru adunare.

- `kernel/src/drivers/gpu_i14.rs`, azi: `e11_pages = (piece + 2 * E11_ZONE_MAX) / PAGE` = 73 728 KiB.
- Cererea adevărată, mai jos în aceeași funcție: `piece + (n_slots + n_ctl_a) * zone_bytes`, cu `n_ctl_a = (acc_n - 1) * n_slots`
  → 2 × 4 = 8 zone × 2 956 KiB + 64 MiB = 89 184 KiB.
- **Propunerea:** rezerva = `piece + n_slots * acc_n * E11_ZONE_MAX` (cel puțin 2 zone, ca azi): 72 MiB fără adunare, 80 MiB la 2,
  **96 MiB la 4**. Adunarea cerută trebuie citită înaintea rezervei. Dacă rezerva timpurie iese `NU`, rândul să spună câți KiB lipsesc.
- **Test QEMU:** forma 6 × 4 cu RAM-ul de sub 4 GiB ocupat după rezervă; trebuie să pice pe codul vechi și să treacă pe cel nou.
  Cu 128 GB simpli, fără ocuparea RAM-ului de jos, testul poate trece și pe codul vechi.
- `memorie insuficienta: 91324416 octeti` e aceeași eroare (89 184 × 1 024), nu un al doilea defect.
- **Fără cod nou (a doua alegere, ~60 %, neîncercat):** pe `cand-708a`, rândul probei 1.4 (200 de pași, ~5 min) pus primul în lista C,
  înaintea lui `antrenare punct-nou`. Dacă trece, bucata de 89 184 KiB rămâne rezervată și 1.6 o refolosește (`ram_vram_host`).

**Predicția (scrisă înainte):** `luata la inceput …: 98304 KiB, DA` 90 %; apoi #513 pornește 95 %. Regula K1 și G1: neschimbate.

## 2. 2.4: E1 DA, E3 DA, **E2 NU** (82 din 149 de cadre; regula cere 90 % în fiecare bloc)

Antrenarea nu simte ecranul (1 002 ‰). Ecranul însă se scrie cu ~92 MB/s: 90,5 ms un cadru întreg, din care ~5 ms pauze.

1. **De citit (fără risc):** tipul memoriei pentru paginile framebuffer-ului, pe nucleul care scrie: biții PAT / PCD / PWT din tabelul
   de pagini, registrul PAT al procesorului (pe nucleul 0 **și** pe celelalte) și MTRR pentru `0xe0000000`. Un rând în raport.
2. **Dacă nu e *write-combining*:** framebuffer-ul (doar el, nu și registrele plăcii) mapat așa, la fel pe toate nucleele, cu `sfence`
   la sfârșitul fiecărei rafale. Restul BAR1 rămâne cum e.
3. **Un rând în plus la probă:** timpul codorului pe cadru, separat de timpul scrierii.
4. Aceeași probă `--ecran-ab`, aceeași regulă E1–E4.

**Predicția (scrisă înainte):** un cadru ≤ 15 ms 75 % (dacă ipoteza se confirmă); E2 DA 70 %; E1 DA 85 %.
Nu blochează 1.6: dacă 5 cadre pe secundă în cel mai greu caz ajung, hotărăsc centrul / Adrian.
