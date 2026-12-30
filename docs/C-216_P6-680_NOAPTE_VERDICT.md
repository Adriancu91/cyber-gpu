# C-216 — verdictul probei P6-680 pe forma nopții (`cand-908f` = `b976dc1`, 30 dec 2026, 05:42–05:54)

Sesiunea Cyber-GPU 554 (cloud, fără placă). Sursa: `rezultate/2026-12-30-workstation-n680/REZULTAT.md` și raportul
`rezultate/os-automat/2026-12-30/ciclu-auto-20261230-0554-randuri-513.txt` (r. 194, 241–255, 524, 586) din hub. Nota
centrului la C-216 (30 dec 06:00): verdictul + „de lămurit: rândul plăcii spune spațiul vechi 73 728 B și cel mai mare
tranzit al formei 74 240 B, calculul 552 spunea 61 440 B”.

## 1. Verdictul pe regula scrisă înainte (552 §3, §6; 553 §3) — MĂSURAT

| # | Regula (scrisă înainte) | Cifra de pe placă | |
|---|---|---|---|
| N-2 | sumele RP-1 `b1e75b686157278d` / `e212f0c14e9f9797` neschimbate la rândul martor I16 | `b1e75b686157278d` / `e212f0c14e9f9797`, 200 / 200 | **DA** |
| N-3 | `spatiul fiecaruia 77824 B`, verificarea pe pas DA | `spatiul fiecaruia 77824 B … verificarea pe pas: DA` | **DA** |
| N-3b | `spatiul fiecaruia 53248 B` pe bucăți | rândul n-are `--faza-bucati` (R71-1) | **NECITIT** — rămâne pentru primele minute ale nopții de 5 ian |
| N-1 (inf.) | pe rândul procesorului niciun micro-lot 0…2 peste 61 440 B (70 %) | toate 48 de micro-loturi la 71 936…72 448 B, **peste 61 440** | vezi §2: N-1 a fost scris pentru datele nopții; pe acest rând nu se aplică (spațiul vechi al rândului e 73 728 B, niciunul peste el) |
| N-1b (inf.) | pe bucăți niciunul peste 40 960 B | rândul n-are faza pe bucăți | NECITIT |

**Verdict: P6-680 TRECE pe forma nopții** (N-2 și N-3 DA; N-3b nu se poate citi aici, se citește la noapte, iar verificarea
de pe fiecare pas oprește rularea dacă ar fi greșit — `P683-b976dc1.md` R71-1). Liber 1.280 MiB (ca martorul), pasul
348,1 ms față de 347,9 (+0,2 ms, în zgomot). Nimic scris pe disc (`punct.ck` 117 064, același SHA-256 la ambele capete).
**Linia de 5 ianuarie: reparația tranzitului e gata pentru candidat.**

## 2. De ce 73 728 B și nu 61 440 B — predicțiile T554, scrise ÎNAINTEA testului

Ce credem (înainte de calcul): **forma e aceeași, datele nu.** Spațiul vechi nu era o mărime a formei, ci tranzitul
**primului lot** rotunjit în sus la 4 KiB. Rândul martor I16 rulează pe **loturi sintetice** (MT19937, sămânța 0x164, r. 194 și
586 din raport): 3.072 de simboluri trase uniform din 16.384 → în medie **2.801 ± 15 distincte** pe micro-lot (socoteală:
16.384 · (1 − (1 − 1/16.384)^3.072)); măsurat azi 2.772…2.840. Noaptea rulează pe **datele reale** de pe disc, unde primele loturi
au avut 1.217…1.343 de distincte (rapoartele din 24 dec, folosite la 552). Mai multe distincte → tranzit mai mare → primul lot
71 936 B → spațiul vechi 73 728 B la proba I16, 59 648 / 60 160 B → 61 440 B la noapte. Cel mai mare tranzit al formei
(`staging_len_max` = 74 240 B) și spațiul nou (77 824 B) nu depind de date: sunt aceleași în ambele, ca la 552 (T552-4).

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| T554-1 | biblioteca reface la octet tranzitul și capătul pierderilor MĂSURATE azi (16 × 768, 6 × 512) pentru distinctele măsurate (2.785, 2.815 → 71 936 / 71 680; 2.816 → 72 192 / 71 936; 2.817, 2.831, 2.840 → 72 448 / 72 192) | toate la octet | DA, 85 % |
| T554-2 | spațiul vechi = primul lot rotunjit la 4 KiB: 71 936 → 73 728 și 59 648 / 60 160 → 61 440 | toate trei | DA, 95 % |
| T554-3 | `staging_len_max` la 16 × 768 6 × 512 = 74 240 B (rândul plăcii), spațiul nou 77 824 B | ambele | DA, 95 % |
| T554-4 | pragul rândului I16: cel mai mic număr de distincte cu tranzitul > 73 728 B | între 2.900 și 3.072 (adică ≥ 4 σ peste media datelor sintetice) | DA, 70 % |
| T554-5 | media distinctelor din 48 de micro-loturi măsurate azi stă în media sintetică ± 3 σ/√48 (2.801 ± 6,3) | DA | DA, 75 % |

Regula: lămurirea e confirmată dacă T554-1, T554-2 și T554-3 sunt DA. T554-4 și T554-5 sunt informative.

## 3. Rezultatul T554 (CALCUL, 5 / 5 DA) — `crates/nvidia-ga104/tests/calc_c216_p680_noapte.rs`

| # | Ieșit | |
|---|---|---|
| T554-1 | toate 48 de tranzite MĂSURATE refăcute la octet; 2.785 / 2.815 → 71 936 / 71 680, 2.816 → 72 192 / 71 936, 2.817 / 2.831 / 2.840 → 72 448 / 72 192 | **DA** |
| T554-2 | 71 936 → 73 728; 59 648 → 61 440; 60 160 → 61 440 | **DA** |
| T554-3 | `staging_len_max` = 74 240 B → spațiul nou 77 824 B (= rândul plăcii) | **DA** |
| T554-4 | pragul rândului I16: **3.009 distincte** (cu ~14 σ peste media sintetică: pe datele sintetice nu se atinge practic niciodată) | **DA** |
| T554-5 | media măsurată 2.802,3, sintetic 2.801,3 ± 6,3 | **DA** |

**Lămurirea (regula: T554-1…3 DA): confirmată.** Nu e o contradicție între calculul 552 și rândul plăcii: amândouă sunt
corecte, pe date diferite. Spațiul vechi (dinainte de P6-680) se lua din **primul lot**: 73 728 B la rândul I16 (loturi
sintetice, ~2.800 de simboluri distincte din 3.072), 61 440 B la noapte (date reale, ~1.300 de distincte). De aceea pragul vechi
al nopții era jos (1.473 de distincte) și cel al rândului I16 sus (3.009). Spațiul nou (77 824 B) e al formei, nu al datelor:
P6-680 acoperă orice lot al formei, la ambele. Ce rămâne de citit la noapte (5 ian), pe datele reale: N-1 (niciun micro-lot 0…2
peste 61 440 B pe rândul procesorului, informativ — azi nu se mai poate depăși nimic, verificarea pe pas e DA) și N-3b.

Greșeala noastră (mică): la 552 am scris N-1 cu pragul 61 440 B fără să spunem că e al datelor nopții; o probă pe loturi
sintetice îl depășește la toate micro-loturile. De acum, la orice prag luat din primul lot, notăm și pe ce date.
