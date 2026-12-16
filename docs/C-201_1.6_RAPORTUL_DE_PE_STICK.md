# C-201 p.3 — raportul 1.6 de pe stick, citit; jurnalul plăcii gol spune unde s-a oprit OS-ul

Sesiunea 467 (17 dec 2026, 00:05–, cloud, fără placă). Continuă `C-201_1.6_CAND708E_VERDICT.md`. Sursele (MĂSURAT, din hub): raportul
`raport-20261216-1558.txt` (copiat la octet în `tests/date/c201_raport_1216_1558.txt`) și nota centrului din 16 dec 23:59
(`placa/COADA.md`). Citirea: `c201_taiat`, T480. Nicio regulă și niciun prag schimbat.

## 1. Predicțiile scrise pe 16 dec, înaintea raportului

| Ce | Predicția | Cifra | Rezultat |
|---|---|---|---|
| `rs1_progress`: heap-ul între primul și ultimul rând | DA 97 % | 331 → 332 MiB pe 30 990 de pași | **DA**, împlinită |
| ultima fereastră față de prima ≤ 1 010 ‰ | 90 % | 274 177 / 307 537 µs = 891 ‰ | împlinită, **dar vezi mai jos** |

**Cifra de 891 ‰ arată mai bine decât e.** Prima fereastră de 2 000 de pași e mai lentă din alt motiv (+33 ms pe pas, ~67 s în total;
cauza n-o știu). Citirea cinstită pornește de la a doua: 274 217 → 274 177 µs = **999 ‰**. Cele 16 ferestre de după prima stau între
273 669 și 275 225 µs (5,7 ‰ între ele). Deci pasul n-a încetinit în 2 h 30.

**Verdictul K1 rămâne cel din 16 dec:** R-S3 DA; N1, N2, N3, R-S1, R-S2, G1 NEDECIS; sfatul pentru 1.7 NEDECIS. Raportul nu are rândurile
pe care le cere regula, iar cele de mai sus sunt informative. G1 (pregătirea, ~3 ms dintr-un pas de 274 ms) nu se poate scoate din ele.

## 2. Ce arată `gpu-jurnal-549.txt` (creat 18:49:34, 0 octeți)

Ordinea din codul OS (`cand-708e`, citit): „eliberez memoria pasilor” (18:49:32) → memoria eliberată, lanțul închis → `close_and_check` →
`copy_to_stick`: citește jurnalul de pe discul propriu, **creează** fișierul pe stick, îl **scrie** dintr-o bucată, îl golește → abia apoi
rândurile pe ecran. Mărimea fișierului se scrie în dosar la urmă, după toate datele (`fat32.rs`, pasul 4).

- **Eliberarea memoriei nu mai e suspectă (DEDUS):** s-a terminat în cel mult ~2 s. Ce am scris pe 16 dec („locul e între cele două
  rânduri”) se îngustează mult.
- **Scrierea jurnalului pe stick nu s-a încheiat cu bine (DEDUS).** Altfel fișierul ar avea mărimea lui. Sunt două feluri:
  - **A. oprire în timpul scrierii.** Tot OS-ul are **un singur lacăt pentru toate discurile** (`vfs.rs`, `MOUNTS`), ținut cât durează
    scrierea. Cât e ținut, orice alt fir care deschide un fișier așteaptă, deci și agentul.
  - **B. stick-ul n-a mai răspuns**, scrierea s-a întors cu eroare (5 s pentru fiecare transfer fără răspuns), iar OS-ul a mers mai
    departe la rândurile de pe ecran. Atunci explicația OS-ului (ecranul lent, P6-506) poate fi și ea adevărată.
- **Amândouă explică tăcerea agentului**, pe care ecranul lent singur n-o explica: el își ia cheia de pe stick (`/usb/github.token`).
- **Nu e mărimea jurnalului:** rândurile de rutină stau într-un inel limitat, iar 9 jurnale de 350–1 008 KB din 11–16 dec (probe de până
  la 20 000 de pași) sunt întregi în hub. Deci nu pică mereu; de ce acum, nu știu.

## 3. Ce urmează din asta

1. **P6-507 trebuie mutat pe discul propriu.** El scrie rândurile rulării tot pe stick, tot dintr-o bucată, înainte de eliberare. Dacă
   stick-ul e de vină, rândurile se pierd iar. Discul propriu a primit 17 puncte de ~1,1 GiB în aceeași rulare, toate recitite bine.
2. **O probă F trecută nu dovedește reparația:** 20 000 de pași au trecut și înainte, pe `cand-691c` și `cand-708c`.
3. **Două citiri fără risc pentru centru** deosebesc A de B mai bine (nota OS, §3).

Nota pentru OS: `integration/cyber-universe/C-201_jurnalul_gol.md`.

## 4. Predicții scrise acum, înaintea cifrelor (17 dec)

| | Predicția |
|---|---|
| jurnalul 1.6 de pe discul propriu (ultimul din `/disk/raport`) e întreg, între 300 KB și 1,1 MB | 85 % |
| `chkdsk` fără reparare pe stick găsește bucăți pierdute | 65 % |
| G1 pe proba F (20 000 de pași, rev-ul `5cfb7fa`; neschimbată din 15 dec) | DA 88 % |

Nimic de aici n-a rulat pe placă în sesiunea asta. Nimic nou pentru placă; codul bibliotecii nu s-a schimbat.
