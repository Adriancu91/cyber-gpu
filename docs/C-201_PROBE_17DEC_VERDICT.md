# C-201 — probele din 17 dec: G1 DA, 2.4 TRECE; de ce s-a oprit 1.6 la capăt (jurnalul de 361 MB, din vina noastră)

Sesiunea 468 (17 dec 2026, 09:05–, cloud, fără placă). Regulile au fost scrise înainte: G1 în `C-197_CAND708C_VERDICT.md` §5, E1–E4 în
`C-198_2.4_ECRAN_IN_ANTRENARE.md` §6. Niciun prag schimbat. Citirea: T481–T484 (CALCUL pe rânduri MĂSURATE).

| Proba | Raport (hub `rezultate/os-automat/2026-12-17/`) | SHA-256 |
|---|---|---|
| F, `cand-739b` (`4712194`, rev `5cfb7fa`) | `ciclu-auto-20261217-0709.txt` | `aa0dbd4c…2f30` |
| 2.4, `cand-708f` (`39bb476`) | `ciclu-auto-20261217-0802.txt` | `aa1b75b7…e808` |
| jurnalul 6 × 4, 400 de pași | `gpu-jurnal-552.txt` (tăiat în hub; mărimea întreagă în raport) | `9863ca07…2001` |
| `ls /disk/raport` | `raport-20261217-0543.txt` | `0434f99f…0703` |

## 1. Verdictele (MĂSURAT)

| Regula | Cifra | Verdict | Predicția |
|---|---|---|---|
| **G1** pregătirea, ultimul sfert ≤ 105 % din primul | 3 219 → 3 222 µs = **100,1 %** | **DA** | DA 88 %: împlinită |
| creșterea pe pas ≤ 5 ns | 0 ns (era 26) | — | 80 %: împlinită |
| pregătirea, primul sfert ≤ 3,4 ms; pasul ± 1 % | 3,22 ms; 70 477 → 70 583 µs | — | 85 %, 90 %: împlinite |
| **R-S1, R-S2** pe proba F | heap 775 → 783 MiB; pasul 100,2 % | **DA, DA** | — |
| **E1** pasul cu ecran / fără | 1 002 ‰ (prag 1 010) | **DA** | DA 85 %: împlinită |
| **E2** ecranul viu | **144 din 144 de cadre**, golul cel mai lung 115 ms | **DA** | DA 70 %: împlinită |
| **E3** rularea; **E4** placa | 400 / 400, `TRECE`; 1 002 ‰, în bandă, la margine | **DA** | — |
| un cadru scris pe ecran ≤ 15 ms | 7,3 ms (era 90,5) | — | 75 %: împlinită |

- **G1 închis:** cauza din 15 dec (`AdamW::scalars`) e confirmată pe placă.
- **2.4 TRECE pe partea Cyber-GPU.** Codorul ia 62 ms dintr-un cadru; la 10 cadre pe secundă încape, la mai multe nu.

## 2. De ce s-a oprit OS-ul la capătul lui 1.6

**Predicția mea din 17 dec, 00:10, a fost greșită.** Am scris că jurnalul de pe discul propriu are 300 KB – 1,1 MB (85 %) și că „nu e mărimea
jurnalului”. El are **361 764 431 de octeți** (MĂSURAT, `gpu-jurnal-039.txt`). Mă uitasem doar la rulări cu un singur lot pe pas.

| Forma | Pași | Jurnalul (MĂSURAT) |
|---|---|---|
| 6 × 1 | 20 000 | 880 495 |
| 6 × 4 | 200 (16 dec) | 2 807 144 |
| 6 × 4 | 400 (17 dec) | 5 036 161 |
| 6 × 4 | 32 990 (1.6) | 361 764 431 |

La 6 × 4 cresc **~11 KB la fiecare pas**, în linie dreaptă. **Cauza e în codul nostru:** `kronos_fast::gen_routine` lasă în memorie cel mult 64 de
rânduri de rutină (`GEN_MAX_PENDING`, gândit pentru un simbol generat). Un pas cu un lot are 52 de rânduri și încape. Cu 4 micro-loturi are
142, deci la fiecare pas două rânduri pleacă „acum”, iar OS-ul scrie odată cu ele tot ce ținea. Refăcut în T483 pe rândurile unui pas real.

**Urmarea (DEDUS, foarte probabil):** după rulare, `copy_to_stick` (`gpu_i6.rs`) copiază tot jurnalul pe stick dintr-o bucată, cu lacătul comun al
discurilor ținut, fără să împingă ceasul de siguranță. Acesta lasă 300 s după ultimul pas. Ultimul pas: 18:49:29; fișierul gol pe stick:
18:49:34; Windows înapoi: ~18:55. Ca să încapă, copia ar fi cerut peste 1,2 MB/s fără pauză. Se explică tot ce s-a văzut: fișierul de 0 octeți
(mărimea se scrie ultima), tăcerea agentului (așteaptă lacătul), repornirea singură. Viteza stick-ului la o scriere așa mare nu e măsurată:
bucățile de 130 și 548 KB dau ~1,7 MB/s, cu care copia ar fi încăput la limită. De aceea scriu „foarte probabil”, nu „dovedit”.

**Proba F nu putea arăta asta:** jurnalele ei au 0,9 și 5 MB.

## 3. Ce înseamnă pentru noaptea 1.7

CALCUL: 304 min la 274 177 µs = 66 526 de pași → jurnal de **~729 MB**, de două ori cât la 1.6. Pe `cand-739b` și pe `main` de azi
`copy_to_stick` e neschimbat, deci mă aștept la aceeași oprire. Modelul, punctul și rândurile rulării ar fi salvate înainte (P6-510), dar nu și
`REZULTAT`, iar restul listei nu ar mai rula.

- **Poarta scrisă (`gate_for_night`): NEDECIS**, chiar cu G1 DA, fiindcă rândurile lui 1.6 s-au pierdut. Regula nu se schimbă; hotărăște centrul.
- **Sfatul meu: DA pentru noaptea 17→18, dar numai pe un candidat care are una dintre reparațiile din §4.** Fără ea: NU.

## 4. Reparația

1. **La noi (făcută):** `kronos_fast::step_routine(note, micro_loturi)`: limita crește cu micro-loturile (64 pentru fiecare, cel mult 1 024, cât inelul OS-ului).
   Cu 1 micro-lot e exact `gen_routine`. Nimic nu se schimbă în ce primește placa; pașii, citirile și erorile pleacă tot imediat.
2. **La OS:** s-o folosească (sau aceeași limită scrisă direct la ei, fără rev nou) și, separat, `copy_to_stick` să aibă o limită de mărime.
   Nota: `integration/cyber-universe/C-201_jurnalul_de_361_MB.md`.

## 5. Predicții scrise înaintea cifrelor (17 dec, 09:30)

| | Predicția |
|---|---|
| 6 × 4 cu limita nouă, orice număr de pași: jurnalul ≤ 2 MB | 90 % |
| 1.7 cu reparația: OS-ul ajunge la `REZULTAT` | 85 % |
| 1.7 fără reparație: OS-ul repornește înainte de `REZULTAT` | 80 % |
| `chkdsk` fără `/f` pe stick: bucăți pierdute de ~361 MB (dacă nu le-a curățat nimeni între timp) | 70 % |
| N1–N3, R-S1…R-S3 pe 1.7 | neschimbate, `C-201_P3_K1_REGULA.md` §5 |

Nimic de aici n-a rulat pe placă în sesiunea asta; `step_routine` pe placă: NETESTAT. Nimic nou pentru placă.
